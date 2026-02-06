"""
Untargeted FGSM Attack on 3D UNet Model with Evaluation
Creates 500 adversarial examples across multiple epsilon values
Evaluates clean vs attacked performance using precision-recall metrics

Author: Claude Code (based on existing codebase)
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import load_model
from tensorflow.keras.optimizers import Adam
import scipy.io as io
import matplotlib.pyplot as plt
import gc
from tqdm import tqdm
from functions import dice_coeff, dice_loss, bce_dice_loss

# Configure GPU
os.environ['CUDA_VISIBLE_DEVICES'] = '0'

# Enable memory growth for GPU
physical_devices = tf.config.list_physical_devices('GPU')
for device in physical_devices:
    tf.config.experimental.set_memory_growth(device, True)

# Set paths
BASE_DIR = os.getcwd()
MODEL_PATH = os.path.join(BASE_DIR, '3DUnet_SCRcloudsv4_1570K', '3DUNet_model.h5')
DATA_DIR = os.path.join(BASE_DIR, '3DUnet_SCRcloudsv4_1570K')
DATASET_PATH = os.path.join(BASE_DIR, '1570K')
OUTPUT_DIR = os.path.join(BASE_DIR, 'untargeted_attack_results')

# Create output directory
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Attack configuration
EPSILON_VALUES = [0.0, 0.0001, 0.00001, 0.001, 0.005, 0.01, 0.05, 0.1]
NUM_SAMPLES = 500  # Total number of samples to test
BATCH_SIZE = 1
TRUTH_OVERLAP = 2  # Pixels overlap threshold for correct detection


def load_truth_data(dataset_path):
    """
    Load target truth data from .mat files using h5py (MATLAB v7.3 format)
    Returns list of targets with frame, row, column information
    """
    import glob
    import h5py

    # Look for Targets.mat files
    target_mat_files = glob.glob(os.path.join(dataset_path, '*_Targets.mat'))

    print(f"Searching for target .mat files in: {dataset_path}")
    print(f"Found {len(target_mat_files)} target .mat files")

    if len(target_mat_files) == 0:
        print("No target .mat files found. Precision-recall evaluation will be skipped.")
        return [], []  # Return empty targetList and framesList

    targetList = []

    # Load targets from .mat files using h5py
    print("Loading target .mat files with h5py...")
    successful_loads = 0

    for target_file in sorted(target_mat_files)[:NUM_SAMPLES]:
        try:
            with h5py.File(target_file, 'r') as f:
                if 'Targets' not in f:
                    print(f"Warning: 'Targets' not found in {os.path.basename(target_file)}")
                    continue

                targets_group = f['Targets']

                if 'Frame' not in targets_group:
                    print(f"Warning: 'Frame' not found in Targets for {os.path.basename(target_file)}")
                    continue

                frame_refs = targets_group['Frame']  # Shape: (10, 1) with references

                # Convert MATLAB structure to dictionary format
                targets_dict = {}

                # Loop through each target (max 10)
                for t_idx in range(min(10, frame_refs.shape[0])):
                    try:
                        # Dereference to get the actual Frame data
                        frame_ref = frame_refs[t_idx, 0]
                        frame_data = f[frame_ref]

                        # Extract Row and Column
                        if 'Row' in frame_data and 'Column' in frame_data:
                            rows = np.array(frame_data['Row']).flatten()
                            cols = np.array(frame_data['Column']).flatten()

                            # Ensure we have exactly 32 frames
                            if len(rows) < 32:
                                rows = np.pad(rows, (0, 32 - len(rows)), constant_values=np.nan)
                                cols = np.pad(cols, (0, 32 - len(cols)), constant_values=np.nan)

                            targets_dict[t_idx + 1] = {
                                'rows': rows[:32],
                                'cols': cols[:32]
                            }

                    except Exception as e:
                        # Skip this target if there's an error
                        continue

                if len(targets_dict) > 0:
                    targetList.append(targets_dict)
                    successful_loads += 1

                    if (successful_loads % 100) == 0:
                        print(f"  Loaded {successful_loads} files...")

        except Exception as e:
            if successful_loads < 3:  # Show detailed error for first few failures
                print(f"Warning: Could not load {os.path.basename(target_file)}: {e}")
            continue

    print(f"Successfully loaded {len(targetList)} target files")
    return targetList, []  # Return empty framesList for compatibility


def create_untargeted_fgsm_attack(model, x, y_true, epsilon, batch_size=1):
    """
    Create adversarial examples using untargeted FGSM
    Maximizes the loss to degrade model performance

    Args:
        model: The trained model
        x: Input data (unnormalized, range ~[1, 684])
        y_true: Ground truth masks (needed to compute loss)
        epsilon: Perturbation magnitude (scaled to data range)
        batch_size: Batch size for processing
    """
    # Get data range for proper clipping
    data_min = float(x.min())
    data_max = float(x.max())
    data_range = data_max - data_min

    # Scale epsilon to the data range
    # If data is [1, 684], epsilon=0.01 means 1% of range = 6.83
    scaled_epsilon = epsilon * data_range

    print(f"\nGenerating adversarial examples:")
    print(f"  Epsilon: {epsilon:.6f} (scaled: {scaled_epsilon:.2f})")
    print(f"  Data range: [{data_min:.1f}, {data_max:.1f}]")

    x_adv = np.zeros_like(x)
    num_samples = x.shape[0]
    num_batches = int(np.ceil(num_samples / batch_size))

    for i in tqdm(range(num_batches), desc=f"FGSM ε={epsilon:.6f}"):
        start_idx = i * batch_size
        end_idx = min((i + 1) * batch_size, num_samples)
        batch_x = x[start_idx:end_idx]
        batch_y = y_true[start_idx:end_idx]

        try:
            x_tensor = tf.convert_to_tensor(batch_x, dtype=tf.float32)
            y_tensor = tf.convert_to_tensor(batch_y, dtype=tf.float32)

            with tf.GradientTape() as tape:
                tape.watch(x_tensor)
                prediction = model(x_tensor, training=False)

                # Untargeted attack: maximize the loss
                # Compute loss with respect to ground truth
                loss = bce_dice_loss(y_tensor, prediction)

            # Get gradient and apply FGSM
            gradient = tape.gradient(loss, x_tensor)

            # Untargeted: perturb in the direction of the gradient to INCREASE loss
            # Sign of gradient points toward higher loss
            perturbation = scaled_epsilon * tf.sign(gradient)
            batch_adv = tf.clip_by_value(x_tensor + perturbation, data_min, data_max)
            x_adv[start_idx:end_idx] = batch_adv.numpy()

        except Exception as e:
            print(f"Error on batch {i}: {str(e)}")
            x_adv[start_idx:end_idx] = batch_x
            continue

        # Clear memory periodically
        if i % 10 == 0:
            tf.keras.backend.clear_session()
            gc.collect()

    return x_adv


def evaluate_model_predictions(model, x_test, batch_size=1):
    """
    Generate model predictions
    """
    predictions = []
    num_samples = x_test.shape[0]
    num_batches = int(np.ceil(num_samples / batch_size))

    for i in tqdm(range(num_batches), desc="Generating predictions"):
        start_idx = i * batch_size
        end_idx = min((i + 1) * batch_size, num_samples)
        batch_pred = model.predict(x_test[start_idx:end_idx], verbose=0)
        predictions.append(batch_pred)

        if i % 10 == 0:
            gc.collect()

    predictions = np.concatenate(predictions, axis=0)
    return predictions


def evaluate_precision_recall(predictions, targetList, truth_overlap=2):
    """
    Evaluate precision and recall following the logic from evaluateMLDetectorv2.m

    Args:
        predictions: Model predictions (500, 32, 32, 32, 1)
        targetList: List of target dictionaries with Frame/Row/Column info
        truth_overlap: Pixel distance threshold for correct detection

    Returns:
        precision, recall arrays
    """
    print("\nEvaluating precision and recall...")

    results_matrix = []
    num_ground_truths = 0

    # Ensure predictions shape matches expected format
    if len(predictions.shape) == 5:
        predictions = np.squeeze(predictions, axis=-1)  # (500, 32, 32, 32)

    # Count ground truths and process each frame stack
    for i in range(min(len(targetList), predictions.shape[0])):
        targets = targetList[i]

        # Count ground truths (targets within 32x32 frame)
        if isinstance(targets, dict):
            # Handle dictionary structure from text files
            for target_num in targets.keys():
                rows = targets[target_num]['rows']
                cols = targets[target_num]['cols']

                # Count valid positions (not NaN and within bounds)
                for j in range(len(rows)):
                    if not np.isnan(rows[j]) and not np.isnan(cols[j]):
                        if rows[j] < 32 and cols[j] < 32:
                            num_ground_truths += 1

        # Process each frame in the stack (32 frames)
        for j in range(predictions.shape[1]):
            # Get prediction for this frame
            img = predictions[i, j, :, :]
            img = np.round(img, 3)

            # Find all predicted points (threshold > 0)
            ptsX, ptsY = np.where(img > 0)
            statistics = img[ptsX, ptsY]

            # Track which targets have been detected
            targ_flag = np.ones(10, dtype=bool)

            # Process each predicted point
            for k in range(len(ptsX)):
                detected = False

                # Check against each target
                if isinstance(targets, dict):
                    for target_num in targets.keys():
                        try:
                            rows = targets[target_num]['rows']
                            cols = targets[target_num]['cols']

                            # Get target position for this frame
                            if j < len(rows):
                                targ_row = rows[j]
                                targ_col = cols[j]

                                # Skip if target position is NaN (not present in this frame)
                                if np.isnan(targ_row) or np.isnan(targ_col):
                                    continue

                                # Check distance to target
                                dist = np.sqrt((ptsX[k] - targ_row)**2 + (ptsY[k] - targ_col)**2)

                                # Use target_num-1 as index for targ_flag (convert to 0-indexed)
                                flag_idx = target_num - 1
                                if 0 <= flag_idx < 10:
                                    if dist <= truth_overlap and targ_flag[flag_idx]:
                                        # True positive
                                        results_matrix.append([i, j, target_num, k, statistics[k], 1, 0])
                                        targ_flag[flag_idx] = False
                                        detected = True
                                        break
                        except Exception as e:
                            continue

                # If not near any target, it's a false positive
                if not detected:
                    results_matrix.append([i, j, 0, k, statistics[k], 0, 1])

        if (i + 1) % 100 == 0:
            print(f"Processed {i+1}/{len(targetList)} frame stacks")

    # Convert to numpy array
    results_matrix = np.array(results_matrix)

    if len(results_matrix) == 0:
        print("Warning: No detections found!")
        return np.array([0]), np.array([0])

    # Sort by prediction confidence (descending)
    results_matrix = results_matrix[results_matrix[:, 4].argsort()[::-1]]

    # Calculate cumulative precision and recall
    num_rows = len(results_matrix)
    precision = np.zeros(num_rows)
    recall = np.zeros(num_rows)

    for i in range(num_rows):
        # Cumulative true positives
        tp = np.sum(results_matrix[:i+1, 5])
        # Cumulative false positives
        fp = np.sum(results_matrix[:i+1, 6])

        # Precision = TP / (TP + FP)
        precision[i] = tp / (i + 1) if (i + 1) > 0 else 0

        # Recall = TP / total ground truths
        recall[i] = tp / num_ground_truths if num_ground_truths > 0 else 0

    print(f"Total detections: {num_rows}")
    print(f"Total ground truths: {num_ground_truths}")
    print(f"Max recall: {recall[-1]:.4f}")

    return precision, recall


def calculate_auc(precision, recall):
    """Calculate Area Under Curve for precision-recall"""
    # Sort by recall
    sorted_indices = np.argsort(recall)
    recall_sorted = recall[sorted_indices]
    precision_sorted = precision[sorted_indices]

    # Calculate AUC using trapezoidal rule (use trapezoid for newer numpy)
    try:
        auc = np.trapezoid(precision_sorted, recall_sorted)
    except AttributeError:
        # Fall back to trapz for older numpy versions
        auc = np.trapz(precision_sorted, recall_sorted)
    return auc


def main():
    print("=" * 80)
    print("Untargeted FGSM Attack on 3D UNet Model")
    print("=" * 80)
    print(f"TensorFlow version: {tf.__version__}")
    print(f"GPU available: {tf.config.list_physical_devices('GPU')}")

    # Load the model
    print("\nLoading 3D UNet model...")
    model = load_model(MODEL_PATH,
                      custom_objects={'dice_coeff': dice_coeff,
                                    'dice_loss': dice_loss,
                                    'bce_dice_loss': bce_dice_loss},
                      compile=False)

    model.compile(optimizer=Adam(learning_rate=1e-4),
                 loss=bce_dice_loss,
                 metrics=[dice_coeff])

    print("Model loaded successfully!")
    model.summary()

    # Load test data
    print("\nLoading test data...")
    x_test = np.load(os.path.join(DATA_DIR, 'h5_ArrayReshaped.npy'))
    y_test = np.load(os.path.join(DATA_DIR, 'matrixOf_Targets_Masks.npy'))

    # Limit to NUM_SAMPLES
    x_test = x_test[:NUM_SAMPLES]
    y_test = y_test[:NUM_SAMPLES]

    print(f"Data shapes - X: {x_test.shape}, Y: {y_test.shape}")
    print(f"Data range - X: [{x_test.min():.3f}, {x_test.max():.3f}]")

    # DO NOT NORMALIZE - Model was trained on unnormalized data [1, 684]
    print("Using unnormalized data (model expects raw pixel values)")


    # Load truth data for evaluation
    print("\nLoading ground truth data...")
    try:
        targetList, framesList = load_truth_data(DATASET_PATH)
        print(f"Loaded {len(targetList)} target files")
    except Exception as e:
        print(f"Warning: Could not load truth data: {e}")
        print("Continuing with dice coefficient evaluation only...")
        targetList = None

    # Store results
    all_results = {
        'epsilon_values': EPSILON_VALUES,
        'dice_scores': [],
        'precision_recall': []
    }

    # Evaluate for each epsilon value
    for epsilon in EPSILON_VALUES:
        print("\n" + "=" * 80)
        print(f"Processing epsilon = {epsilon:.4f}")
        print("=" * 80)

        # Create adversarial examples
        if epsilon == 0.0:
            print("Using clean data (epsilon=0)")
            x_adv = x_test
        else:
            x_adv = create_untargeted_fgsm_attack(model, x_test, y_test, epsilon, BATCH_SIZE)

        # Generate predictions
        print("\nGenerating predictions...")
        predictions = evaluate_model_predictions(model, x_adv, BATCH_SIZE)

        # Calculate dice coefficient
        print("\nCalculating Dice coefficient...")
        dice_scores = []
        for i in range(len(y_test)):
            dice = dice_coeff(
                tf.constant(y_test[i:i+1], dtype=tf.float32),
                tf.constant(predictions[i:i+1], dtype=tf.float32)
            ).numpy()
            dice_scores.append(dice)

        mean_dice = np.mean(dice_scores)
        print(f"Mean Dice Score: {mean_dice:.4f}")
        all_results['dice_scores'].append(mean_dice)

        # Show detection statistics
        print(f"\nDetection Statistics:")
        print(f"  Predictions > 0.0: {100*np.sum(predictions > 0.0)/predictions.size:.2f}%")
        print(f"  Predictions > 0.3: {100*np.sum(predictions > 0.3)/predictions.size:.2f}%")
        print(f"  Predictions > 0.5: {100*np.sum(predictions > 0.5)/predictions.size:.2f}%")
        print(f"  Max prediction: {predictions.max():.4f}")
        print(f"  Mean prediction: {predictions.mean():.4f}")

        # Calculate precision-recall if truth data available
        if targetList is not None and len(targetList) > 0:
            try:
                precision, recall = evaluate_precision_recall(predictions, targetList, TRUTH_OVERLAP)

                if len(precision) > 1 and precision[0] > 0:
                    auc = calculate_auc(precision, recall)
                    print(f"Precision-Recall AUC: {auc:.4f}")

                    all_results['precision_recall'].append({
                        'epsilon': epsilon,
                        'precision': precision,
                        'recall': recall,
                        'auc': auc
                    })
                else:
                    print("Warning: Precision-recall evaluation returned no valid results")
            except Exception as e:
                print(f"Warning: Precision-recall evaluation failed: {e}")
                print("Continuing with Dice coefficient evaluation only...")

        # Save predictions
        save_path = os.path.join(OUTPUT_DIR, f'predictions_epsilon_{epsilon:.4f}.mat')
        io.savemat(save_path, {
            'predictions': predictions,
            'epsilon': epsilon,
            'dice_score': mean_dice
        })

        # Clear memory
        gc.collect()
        tf.keras.backend.clear_session()

    # Save summary results
    print("\n" + "=" * 80)
    print("Saving results...")
    print("=" * 80)

    # Save numerical results
    np.save(os.path.join(OUTPUT_DIR, 'all_results.npy'), all_results)

    # Create visualizations
    print("\nGenerating visualizations...")

    # Plot 1: Dice Score vs Epsilon
    plt.figure(figsize=(10, 6))
    plt.plot(EPSILON_VALUES, all_results['dice_scores'], 'b-o', linewidth=2, markersize=8)
    plt.xlabel('Epsilon', fontsize=12)
    plt.ylabel('Dice Coefficient', fontsize=12)
    plt.title('Model Performance Degradation under FGSM Attack', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'dice_vs_epsilon.png'), dpi=300, bbox_inches='tight')
    plt.close()

    # Plot 2: Precision-Recall curves
    if len(all_results['precision_recall']) > 0:
        plt.figure(figsize=(12, 8))

        for pr_data in all_results['precision_recall']:
            epsilon = pr_data['epsilon']
            precision = pr_data['precision']
            recall = pr_data['recall']
            auc = pr_data['auc']

            label = f'ε={epsilon:.4f} (AUC={auc:.3f})'
            plt.plot(recall, precision, linewidth=2, label=label)

        plt.xlabel('Recall', fontsize=12)
        plt.ylabel('Precision', fontsize=12)
        plt.title('Precision-Recall Curves: Clean vs Adversarial', fontsize=14)
        plt.legend(loc='best', fontsize=10)
        plt.grid(True, alpha=0.3)
        plt.xlim([0, 1])
        plt.ylim([0, 1])
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, 'precision_recall_curves.png'), dpi=300, bbox_inches='tight')
        plt.close()

    # Plot 3: Sample comparison
    idx = 0
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))

    for i, epsilon in enumerate(EPSILON_VALUES[:4]):
        # Load predictions
        pred_file = os.path.join(OUTPUT_DIR, f'predictions_epsilon_{epsilon:.4f}.mat')
        pred_data = io.loadmat(pred_file)
        predictions = pred_data['predictions']

        # Original
        axes[0, i].imshow(x_test[idx, 15, :, :, 0], cmap='gray')
        axes[0, i].set_title(f'ε={epsilon:.4f}\nInput')
        axes[0, i].axis('off')

        # Prediction
        axes[1, i].imshow(predictions[idx, 15, :, :, 0], cmap='hot')
        axes[1, i].set_title(f'Prediction\nDice={all_results["dice_scores"][i]:.3f}')
        axes[1, i].axis('off')

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'sample_predictions.png'), dpi=300, bbox_inches='tight')
    plt.close()

    # Print summary
    print("\n" + "=" * 80)
    print("ATTACK SUMMARY")
    print("=" * 80)
    print(f"\nNumber of samples tested: {NUM_SAMPLES}")
    print(f"Epsilon values: {EPSILON_VALUES}")
    print("\nDice Scores:")
    for i, epsilon in enumerate(EPSILON_VALUES):
        dice = all_results['dice_scores'][i]
        degradation = (all_results['dice_scores'][0] - dice) / all_results['dice_scores'][0] * 100
        print(f"  ε={epsilon:.4f}: Dice={dice:.4f} (Degradation: {degradation:.2f}%)")

    if len(all_results['precision_recall']) > 0:
        print("\nPrecision-Recall AUC:")
        for pr_data in all_results['precision_recall']:
            print(f"  ε={pr_data['epsilon']:.4f}: AUC={pr_data['auc']:.4f}")

    print(f"\nAll results saved to: {OUTPUT_DIR}")
    print("\nAttack completed successfully!")


if __name__ == "__main__":
    main()
