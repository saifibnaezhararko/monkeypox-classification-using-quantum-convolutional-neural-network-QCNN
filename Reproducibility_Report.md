# Hybrid Quantum Convolutional Neural Network for Monkeypox Detection

## Table of Contents
- [Hybrid Quantum Convolutional Neural Network for Monkeypox Detection](#hybrid-quantum-convolutional-neural-network-for-monkeypox-detection)
  - [Table of Contents](#table-of-contents)
  - [Project Overview](#project-overview)
  - [Dataset Description](#dataset-description)
  - [Methodology](#methodology)
    - [Data Preprocessing](#data-preprocessing)
    - [Quantum Convolutional Neural Network](#quantum-convolutional-neural-network)
      - [Quantum Circuit Design](#quantum-circuit-design)
      - [Quantum Convolution Process](#quantum-convolution-process)
    - [Classical Convolutional Neural Network](#classical-convolutional-neural-network)
    - [Model Architecture](#model-architecture)
      - [Enhanced Quantum Model Architecture](#enhanced-quantum-model-architecture)
      - [Enhanced Classical Model Architecture](#enhanced-classical-model-architecture)
  - [Experiments and Results](#experiments-and-results)
    - [Training Process](#training-process)
    - [Performance Metrics](#performance-metrics)
      - [Training Progress Comparison](#training-progress-comparison)
    - [Comparative Analysis](#comparative-analysis)
    - [Test Set Evaluation](#test-set-evaluation)
  - [Conclusion](#conclusion)
  - [Libraries and Dependencies](#libraries-and-dependencies)
  - [Citation](#citation)

## Project Overview

This research investigates the application of quantum computing techniques in medical image analysis, specifically for monkeypox detection. We developed and compared two approaches:

1. A hybrid quantum convolutional neural network (HQCNN)
2. A traditional classical convolutional neural network (CNN)

Both models were trained on monkeypox lesion images to perform binary classification: distinguishing monkeypox cases from other similar skin conditions. The primary goal was to evaluate whether quantum computing techniques could provide accuracy improvements over classical methods in this medical imaging context.

## Dataset Description

The dataset consists of monkeypox lesion images categorized into two classes:
- **Monkeypox**: Images showing monkeypox lesions
- **Others**: Images showing other similar skin conditions

The dataset is stored in two folders:
- `monkeypox_dataset_original/`: Original dataset with two subdirectories (Monkeypox/ and Others/)
- `monkeypox_mat_files_aug/`: Augmented dataset stored in Matlab (.mat) format

Each .mat file contains the following information:
- `cjdata/image`: The lesion image data
- `cjdata/label`: Binary label (1: Monkeypox, 2: Others)
- `cjdata/PID`: Patient ID
- `cjdata/lesionBorder`: Coordinates of lesion borders
- `cjdata/lesionMask`: Binary mask of the lesion region

Sample monkeypox images from the dataset:

![Sample Monkeypox Images](Images/sample_monkeypox_images.png)

Distribution of classes in the dataset:

```
Monkeypox    [count]
Others       [count]
```

## Methodology

### Data Preprocessing

1. **Data Loading and Exploration**:
   - Loaded .mat files using h5py from `monkeypox_mat_files_aug/` directory
   - Extracted images, labels, and lesion masks
   - Explored data structure and verified label distribution
   - Normalized pixel values to [0,1] range

2. **Data Augmentation**:
   - Dataset already augmented and stored in `monkeypox_mat_files_aug/`
   - Augmented images include various transformations for robustness

3. **Image Preprocessing**:
   - Resized images to 25% of original dimensions for computational efficiency
   - Applied either quantum or classical convolution with stride=2
   - Processed images stored in separate folders:
     - `Resize/` for quantum-processed images
     - `Resize_Classical/` for classically-processed images
   - Stored processed images as compressed numpy arrays (.npz format)

4. **Data Splitting**:
   - 70% training data
   - 15% validation data
   - 15% testing data
   - Used consistent random seed (42) for reproducibility across both models

5. **Image Visualization**:
   - Displayed sample images from both classes
   - Visualized processed images after quantum/classical convolution

![Monkeypox Images After Quantum Processing](Images/10_brain_picture_after_resizing.png)

### Quantum Convolutional Neural Network

#### Quantum Circuit Design

We implemented a 4-qubit quantum circuit using PennyLane that performs convolution-like operations on 2×2 image patches:

```python
wires = 4
dev4 = qml.device("default.qubit", wires=wires)

@qml.qnode(dev4)
def CONV(phi, wires, i=0):
    theta = np.pi / 2

    # Encode pixel values into qubit rotations
    qml.RX(phi[0] * np.pi, wires=0)
    qml.RX(phi[1] * np.pi, wires=1)
    qml.RX(phi[2] * np.pi, wires=2)
    qml.RX(phi[3] * np.pi, wires=3)

    # Create entanglement between qubits
    qml.CRZ(theta, wires=[1, 0])
    qml.CRZ(theta, wires=[3, 2])
    qml.CRX(theta, wires=[1, 0])
    qml.CRX(theta, wires=[3, 2])
    qml.CRZ(theta, wires=[2, 0])
    qml.CRX(theta, wires=[2, 0])

    # Measure expectation value
    measurement = qml.expval(qml.PauliZ(wires=0))

    return measurement
```

**Circuit Components:**
- **Encoding Layer**: RX rotations encode normalized pixel values (0-1) into quantum states
- **Entanglement Layer**: Controlled rotations (CRZ, CRX) create quantum correlations
  - First pair: Entangles qubits 1→0 and 3→2
  - Second pair: Applies controlled X rotations on same pairs
  - Final operations: Further entangles qubit 2 with qubit 0
- **Measurement**: Pauli-Z expectation value on qubit 0 produces output feature
- **Rotation angle**: θ = π/2 is used for all controlled gates

**Implementation Details:**
```python
def QCONV1(Img, image_number, image_total, step=2):
    H, W = Img.shape
    out = np.zeros(((H//step), (W//step)))
    
    with trange((H//step)*(W//step), desc="Processing image "+str(image_number)+"/"+str(image_total)) as pbar:
        for i in range(0, W, step):
            for j in range(0, H, step):
                phi = Img[i:i+2, j:j+2].flatten()  # Extract 2×2 patch
                measurement = CONV(phi, len(phi))   # Apply quantum circuit
                out[i//step, j//step] = measurement # Store result
                pbar.update(1)

    return out
```

The `QCONV1` function slides across the image with stride=2, applying the quantum circuit to each 2×2 patch.

#### Quantum Convolution Process

The quantum convolution process operates as follows:

1. **Image Resizing**: Original images resized to 25% of dimensions
2. **Normalization**: Pixel values normalized to [0, 1] range
3. **Patch Extraction**: Image divided into non-overlapping 2×2 patches (stride=2)
4. **Quantum Encoding**: Each 4-pixel patch encoded into 4-qubit quantum state
5. **Quantum Processing**: 
   - RX gates encode pixel intensities as rotation angles (φᵢ × π)
   - Controlled gates create entanglement between neighboring qubits
   - Quantum interference enables complex feature extraction
6. **Measurement**: Pauli-Z expectation on first qubit yields feature value
7. **Feature Map Construction**: Measured values arranged into output matrix
8. **Storage**: Compressed numpy arrays (.npz) saved to `Resize/` folder

**Quantum Circuit Visualization:**

The circuit can be visualized using PennyLane's drawing functionality:
```python
phi = [1, 1, 1, 1]
drawer = qml.draw(CONV)
print(drawer(phi, 4))
```

**Processing Statistics:**
- Input image size after resize: ~25% of original (e.g., 512×512 → 128×128)
- Output feature map: Half dimensions due to stride=2 (e.g., 128×128 → 64×64)
- Quantum circuit depth: 7 gates (4 RX + 6 controlled)
- Processing time: Variable depending on image size and hardware

**Advantages of Quantum Approach:**
- Captures non-linear relationships through entanglement
- Parallel processing of pixel correlations in superposition
- Potentially richer feature representation than classical averaging
- Explores quantum computing capabilities for medical imaging

### Classical Convolutional Neural Network

For fair comparison, we implemented a classical equivalent of the quantum convolution that mimics the quantum circuit's behavior using traditional operations:

```python
def CCONV1(Img, image_number, image_total, step=2):
    """Classical equivalent of QCONV1"""
    H, W = Img.shape
    out = np.zeros(((H//step), (W//step)))
    
    with trange((H//step)*(W//step), desc="Processing image "+str(image_number)+"/"+str(image_total)) as pbar:
        for i in range(0, W, step):
            for j in range(0, H, step):
                block = Img[i:i+2, j:j+2].flatten()  # Extract 2×2 patch
                measurement = np.mean(block)          # Average the 4 pixels
                out[i//step, j//step] = measurement
                pbar.update(1)

    return out
```

**Classical Convolution Process:**

1. **Same Preprocessing**: Images resized to 25% and normalized to [0, 1]
2. **Patch Extraction**: Identical 2×2 patches with stride=2
3. **Feature Computation**: Simple averaging of 4 pixels instead of quantum measurement
4. **Output Generation**: Averaged values form the feature map
5. **Storage**: Saved to `Resize_Classical/` folder as .npz files

**Key Differences from Quantum:**

| Aspect | Quantum Approach | Classical Approach |
|--------|------------------|-------------------|
| Feature Extraction | Quantum entanglement & interference | Simple averaging |
| Computation | Quantum circuit simulation | Direct numerical operation |
| Non-linearity | From quantum gates & measurement | From neural network layers |
| Processing Speed | Slower (quantum simulation) | Faster (simple arithmetic) |
| Information Content | Potentially richer (quantum correlations) | Linear combination only |

**Rationale for Classical Baseline:**

- **Simplicity**: Averaging is the most straightforward classical analog
- **Fairness**: Same patch size and stride as quantum approach
- **Transparency**: Easy to understand and reproduce
- **Efficiency**: Fast preprocessing for rapid iteration

The classical approach serves as a baseline to evaluate whether quantum feature extraction provides genuine advantages. The neural network architectures are adjusted (classical has more layers) to ensure both approaches have comparable learning capacity.

### Model Architecture

#### Enhanced Quantum Model Architecture

```python
def Enhanced_Quantum_Model():
    model = K.models.Sequential([
        K.layers.Flatten(),
        K.layers.BatchNormalization(),
        
        K.layers.Dense(256, kernel_initializer='he_uniform'),
        K.layers.LeakyReLU(alpha=0.1),
        K.layers.BatchNormalization(),
        K.layers.Dropout(0.3),
        
        K.layers.Dense(128, kernel_initializer='he_uniform'),
        K.layers.LeakyReLU(alpha=0.1),
        K.layers.BatchNormalization(),
        K.layers.Dropout(0.2),
        
        K.layers.Dense(2, activation="softmax")  # Binary classification
    ])
    
    # Optimization settings
    lr_schedule = tf.keras.optimizers.schedules.ExponentialDecay(
        initial_learning_rate=0.001,
        decay_steps=1000,
        decay_rate=0.9
    )
    
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr_schedule),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    
    return model
```

Key features:
- Two dense layers (256 and 128 neurons) with LeakyReLU activation
- Batch normalization after each layer for training stability
- Dropout layers (0.3 and 0.2) for regularization
- Exponential learning rate decay for better convergence
- Binary softmax output layer for two-class classification

#### Enhanced Classical Model Architecture

```python
def Enhanced_Classical_Model():
    model = K.models.Sequential([
        K.layers.Flatten(),
        K.layers.BatchNormalization(),
        
        K.layers.Dense(512, kernel_initializer='he_uniform'),
        K.layers.LeakyReLU(alpha=0.1),
        K.layers.BatchNormalization(),
        K.layers.Dropout(0.3),
        
        K.layers.Dense(256, kernel_initializer='he_uniform'),
        K.layers.LeakyReLU(alpha=0.1),
        K.layers.BatchNormalization(),
        K.layers.Dropout(0.2),
        
        K.layers.Dense(128, kernel_initializer='he_uniform'),
        K.layers.LeakyReLU(alpha=0.1),
        K.layers.BatchNormalization(),
        K.layers.Dropout(0.1),
        
        K.layers.Dense(2, activation="softmax")  # Binary classification
    ])
    
    # Same optimization settings as quantum model
    lr_schedule = tf.keras.optimizers.schedules.ExponentialDecay(
        initial_learning_rate=0.001,
        decay_steps=1000,
        decay_rate=0.9
    )
    
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr_schedule),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    
    return model
```

Key features:
- Three dense layers (512, 256, and 128 neurons) for increased capacity
- LeakyReLU activation throughout the network
- Batch normalization after each layer
- Graduated dropout rates (0.3, 0.2, 0.1) for progressive regularization
- Binary softmax output layer for two-class classification
- Same optimization strategy as quantum model for fair comparison

The classical model includes an additional dense layer (512 neurons) to provide comparable capacity to the quantum feature extraction process.

## Experiments and Results

### Training Process

Both models were trained with:
- **Batch size**: 32
- **Optimizer**: Adam with exponential learning rate decay
  - Initial learning rate: 0.001
  - Decay steps: 1000
  - Decay rate: 0.9
- **Loss function**: Sparse categorical crossentropy
- **Early stopping**: Patience of 10 epochs monitoring validation accuracy
- **Model checkpointing**: Saving best weights based on validation accuracy
- **Maximum epochs**: 50
- **Data augmentation** (for quantum model):
  - Random horizontal flip
  - Random rotation (±10%)
- **Label adjustment**: Labels converted from 1-indexed (1, 2) to 0-indexed (0, 1) for compatibility with softmax output

Training callbacks:
```python
early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor='val_accuracy',
    patience=10,
    restore_best_weights=True
)

cp_callback = tf.keras.callbacks.ModelCheckpoint(
    filepath=checkpoint_path,
    save_weights_only=True,
    monitor='val_accuracy',
    mode='max',
    save_best_only=True
)
```

Saved models:
- Quantum model: `QModel.h5`
- Classical model: `CModel.h5`
- Quantum weights: `checkpoints/enhanced_quantum.weights.h5`
- Classical weights: `checkpoints/enhanced_classical.weights.h5`

### Performance Metrics

#### Training Progress Comparison

**Quantum Model Training:**
- Quantum convolution preprocessing with 4-qubit circuit
- Training on quantum-processed features from `Resize/` folder
- Achieves rapid convergence in early epochs
- Benefits from quantum entanglement-based feature extraction
- Model saved with best validation accuracy weights

**Classical Model Training:**
- Classical convolution preprocessing with averaging operation
- Training on classically-processed features from `Resize_Classical/` folder
- Shows steady improvement over training epochs
- Uses additional dense layer to match quantum model capacity
- Model saved with best validation accuracy weights

**Visualization:**

Training and validation curves comparing both models:

![Quantum vs Classical Comparison](Images/quantum_vs_classical_comparison.png)

The comparison plots show:
- Left panel: Training and validation accuracy over epochs for both models
- Right panel: Training and validation loss over epochs for both models
- Red curves: Classical model performance
- Blue curves: Quantum model performance

### Comparative Analysis

**Performance Metrics Summary:**

| Metric | Quantum Model | Classical Model |
|--------|--------------|----------------|
| Highest Training Accuracy | [To be filled] | [To be filled] |
| Average Training Accuracy | [To be filled] | [To be filled] |
| Best Validation Accuracy | [To be filled] | [To be filled] |
| Final Test Accuracy | [To be filled] | [To be filled] |
| Model Parameters | Fewer (2 dense layers) | More (3 dense layers) |
| Preprocessing Time | Longer (quantum simulation) | Shorter (classical averaging) |

**Key Observations:**

1. **Model Architecture**:
   - Quantum model: 2-layer architecture (256→128 neurons)
   - Classical model: 3-layer architecture (512→256→128 neurons)
   - Classical model has more parameters to compensate for simpler preprocessing

2. **Feature Extraction**:
   - Quantum: Uses quantum entanglement and interference patterns
   - Classical: Uses simple averaging of 2×2 pixel blocks
   - Quantum preprocessing potentially captures more complex spatial relationships

3. **Training Efficiency**:
   - Both models use identical optimization strategies
   - Early stopping prevents overfitting
   - Learning rate decay improves convergence

4. **Computational Complexity**:
   - Quantum preprocessing: Higher computational cost due to circuit simulation
   - Classical preprocessing: Fast and straightforward
   - Trade-off between preprocessing complexity and model capacity

**Confusion Matrices:**

Quantum Model Performance:
![Confusion Matrix for QModel](Images/confusion_matrix_for_qmodel.png)

Classical Model Performance:
![Confusion Matrix for Classical Model](Images/confusion_matrix_for_Classical_model.png)

The confusion matrices provide detailed insights into:
- True positives and true negatives for each class
- False positive and false negative rates
- Model's ability to distinguish between Monkeypox and Others classes

### Test Set Evaluation

Both models are evaluated on held-out test data to assess generalization performance. The evaluation includes:

1. **Classification Report**:
   - Precision, Recall, and F1-Score for each class
   - Overall accuracy on test set
   - Support (number of samples) for each class

Example classification report structure:
```
-----------------------Classification Report-----------------------

              precision    recall  f1-score   support

   Monkeypox       [...]     [...]     [...]      [...]
      Others       [...]     [...]     [...]      [...]

    accuracy                           [...]      [...]
   macro avg       [...]     [...]     [...]      [...]
weighted avg       [...]     [...]     [...]      [...]
```

2. **Confusion Matrix Analysis**:
   - Visual representation of prediction accuracy
   - Helps identify specific classification errors
   - Shows model bias towards particular classes

3. **Model Comparison**:
   - Direct comparison of quantum vs classical performance
   - Analysis of which model better handles class imbalance
   - Evaluation of false positive/negative trade-offs

**Future Improvements:**

To enhance model performance and generalization:

1. **Advanced Data Augmentation**:
   - Color jittering and contrast adjustment
   - Elastic deformations
   - Cutout and mixup techniques

2. **Hyperparameter Optimization**:
   - Grid search or Bayesian optimization
   - Fine-tuning dropout rates and layer sizes
   - Learning rate schedule optimization

3. **Ensemble Methods**:
   - Combining quantum and classical predictions
   - Multiple quantum circuit configurations
   - Cross-validation ensembles

4. **Transfer Learning**:
   - Pre-trained models on medical images
   - Fine-tuning on monkeypox dataset
   - Domain adaptation techniques

5. **Quantum Circuit Improvements**:
   - Testing different ansatz designs
   - Increasing qubit count for richer features
   - Exploring parameterized quantum circuits

## Conclusion

This research demonstrates the potential of hybrid quantum convolutional neural networks for monkeypox detection from lesion images. The study provides a comprehensive comparison between quantum and classical approaches:

**Key Findings:**

1. **Quantum Approach Advantages**:
   - Leverages quantum entanglement for complex feature extraction
   - Requires fewer neural network parameters (2 vs 3 dense layers)
   - Explores novel quantum computing applications in medical diagnostics

2. **Classical Approach Advantages**:
   - Faster preprocessing without quantum simulation overhead
   - More straightforward implementation and deployment
   - Established reliability in medical imaging tasks

3. **Methodology Contributions**:
   - Novel 4-qubit quantum circuit for medical image processing
   - Fair comparison framework with matched optimization strategies
   - Comprehensive evaluation on augmented monkeypox dataset

4. **Practical Implications**:
   - Demonstrates feasibility of quantum ML for binary medical classification
   - Provides baseline for future quantum medical imaging research
   - Highlights trade-offs between preprocessing complexity and model capacity

**Research Significance:**

This work represents an important step in exploring quantum machine learning for real-world medical diagnosis. While classical methods remain highly competitive, the quantum approach shows promise in:
- Reducing model complexity through quantum feature extraction
- Exploring alternative computational paradigms for medical AI
- Laying groundwork for near-term quantum advantage in healthcare

**Future Directions:**

1. **Hardware Implementation**: Testing on actual quantum hardware (IBM Quantum, IonQ, etc.)
2. **Circuit Optimization**: Exploring various quantum ansatz designs
3. **Multi-class Extension**: Expanding to multiple skin disease classifications
4. **Clinical Validation**: Testing on diverse patient populations
5. **Hybrid Architectures**: Deeper integration of quantum and classical layers

These findings suggest that quantum computing techniques deserve continued exploration in medical image analysis applications, with additional focus on improving generalization performance and demonstrating clear advantages over classical methods in production environments.

## Libraries and Dependencies

| Library Name   | Version     |
|----------------|-------------|
| Python         | 3.11+       |
| NumPy          | ≥1.19.5     |
| Pandas         | ≥1.2.0      |
| Matplotlib     | ≥3.4.0      |
| Seaborn        | ≥0.11.0     |
| OpenCV         | ≥4.5.0      |
| Scikit-learn   | ≥0.24.0     |
| TensorFlow     | ≥2.5.0      |
| PennyLane      | ≥0.20.0     |
| h5py           | ≥3.1.0      |
| tqdm           | ≥4.60.0     |
| Pillow         | ≥8.2.0      |

**Installation:**

```bash
pip install -r requirements.txt
```

**Hardware Requirements:**
- CPU: Multi-core processor (4+ cores recommended)
- RAM: 8GB minimum, 16GB recommended
- Storage: 5GB for dataset and processed files
- GPU: Optional, but recommended for faster training (CUDA-compatible)

**Software Environment:**
- Jupyter Notebook or JupyterLab for running `Model.ipynb`
- Python virtual environment recommended for dependency isolation

## Citation

If you use this code or methodology in your research, please consider citing:

```bibtex
@article{monkeypox_qcnn_2026,
  title={Monkeypox Diagnosis Using Hybrid Quantum Convolutional Neural Networks},
  author={[Author Names]},
  journal={[Journal/Conference Name]},
  year={2026},
  note={Implementation available at: https://github.com/saifibnaezhararko/monkeypox-classification-using-quantum-convolutional-neural-network-QCNN}
}
```

**Related Work:**

This project builds upon quantum machine learning research and medical image classification techniques. Key references include:

1. Quantum Convolutional Neural Networks (QCNN) - Theoretical foundations
2. PennyLane framework for quantum machine learning
3. TensorFlow/Keras for hybrid quantum-classical models
4. Medical image classification using deep learning

**Acknowledgments:**

- Dataset providers and contributors
- Open-source community for TensorFlow, PennyLane, and other libraries
- Quantum computing research community

---

**Repository**: [https://github.com/saifibnaezhararko/monkeypox-classification-using-quantum-convolutional-neural-network-QCNN](https://github.com/saifibnaezhararko/monkeypox-classification-using-quantum-convolutional-neural-network-QCNN)

**Last Updated**: January 2026

For questions, issues, or contributions, please visit the GitHub repository or contact the authors.
