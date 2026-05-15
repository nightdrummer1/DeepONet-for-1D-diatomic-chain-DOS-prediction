
# DeepONet for 1D Disordered Atomic Chain Phonon DOS Prediction

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)

## 📝 Description
This repository implements a **Deep Operator Network (DeepONet)** to predict the Phonon Density of States (DOS) for 1D disordered atomic chains. It bypasses expensive eigenvalue calculations, serving as a fast surrogate model to map a given atomic mass distribution to its corresponding phonon DOS.

## ✨ Features
- **Disordered Chain Generation:** Generates random mass distributions (binary or continuous).
- **Physics Data Generation:** Builds the dynamical matrix and solves for eigenvalues to create high-fidelity DOS labels via histogram.
- **DeepONet Architecture:** Implements the Unstacked DeepONet with a trainable bias.
- **Training & Evaluation:** Includes a complete training pipeline with cosine annealing and visualization tools.

## 📁 Project Structure
├── data/ # Dataset generation scripts <br>
├── models/ # DeepONet model definition<br>
├── physics/ # Core physics computations (dynamical matrix, DOS)<br>
├── train.py # Main training script<br>


## 🚀 Getting Started
### Prerequisites
- Python 3.8+
- PyTorch 2.0+
- NumPy, SciPy, Matplotlib

### Installation
1.  Clone the repository:
    ```bash
    git clone https://github.com/your-username/DeepONet-Phonon-DOS.git
    cd DeepONet-Phonon-DOS
2.  Install dependencies:
    ```bash
    pip install -r requirements.txt
### USAGE
    Just open the train.py and start it or:
    
    ```bash
    python -m train.py
### 🙏 Acknowledgements
  Lu et al. (2019) for the DeepONet architecture.
