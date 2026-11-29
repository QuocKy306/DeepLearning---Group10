# Deep Learning Example Programs — PyTorch

PyTorch conversion of the original TensorFlow/Keras examples by Nguyen Hai Duong. The original exercises, datasets, and notebook order are retained. Historical training times and screenshots are reference material from the original examples, not new PyTorch experiment results.

## Environment Setup 1 (local GPU)
1. Use a supported Python 3 environment (Python 3.11 is recommended).
2. For NVIDIA CUDA, select the appropriate PyTorch and TorchVision installation command at https://pytorch.org/get-started/locally/.
3. On Apple Silicon (M1 and later), use the native arm64 Python environment and install PyTorch and TorchVision using pip. No CUDA or cuDNN is required on macOS.
4. Install the remaining packages using the command in Environment Setup 3.
5. Open `0. Getting Started/getting_started.ipynb` to check PyTorch, CUDA, and MPS availability. The model notebooks select CUDA, MPS, or CPU automatically.

## Environment Setup 2 (Google Colab GPU)
1. Visit https://colab.research.google.com/ and sign in.
2. Create or upload a notebook; choose Runtime > Change runtime type > GPU when available.
3. Follow `colab_getting_started.ipynb` for shell commands, package installation, and Google Drive access. Hardware and runtime limits vary. Replace the sample image path with your own existing image.

## Environment Setup 3 (CPU / common dependencies)
Create a virtual environment if needed, then install the packages in the Python environment used by Jupyter:

```bash
python -m pip install torch torchvision numpy scipy matplotlib scikit-learn scikit-image seaborn tensorboard opencv-python ipython jupyter
```

## Usage
1. Extract the archive. Open a terminal in the `examples` directory.
2. Run `jupyter notebook` and open the desired notebook.
3. Select the correct Python kernel and run the cells in order (Run All).
4. MNIST is downloaded through TorchVision when first used; internet access is required unless already cached.
5. For both Human Gender notebooks, download the four `.npy` files from the link in their Data section and place them next to the notebook. For both Emotion Recognition notebooks, use the two `.csv` files from the corresponding Data section. These six files are not included in the original archive; no substitute data are provided.
6. The SegNet and Object Detection notebooks extract their included data ZIPs when required. Run them from `5. Others`.
7. For the Gender Training Utilities example, use `tensorboard --logdir=./logs` to inspect new training logs. Saved model weights use `.pt` files; original screenshots are retained only for illustration.

Training time depends on hardware and software. The converted notebooks have not all been trained end to end; run them with the actual datasets to obtain new metrics.
