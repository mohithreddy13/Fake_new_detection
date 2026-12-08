@echo off
REM Quick CUDA + package version checker — run after install_packages.bat
SET PYTHON=c:\Projects\Fake_news_detection\.venv\Scripts\python.exe

echo.
echo ===== nvidia-smi (driver and GPU info) =====
nvidia-smi

echo.
echo ===== Python package versions =====
%PYTHON% -c "import sys, numpy, pandas, sklearn, matplotlib, nltk; print('Python:    ', sys.version); print('NumPy:     ', numpy.__version__); print('Pandas:    ', pandas.__version__); print('Sklearn:   ', sklearn.__version__); print('Matplotlib:', matplotlib.__version__); print('NLTK:      ', nltk.__version__)"

echo.
echo ===== TensorFlow version =====
%PYTHON% -c "import tensorflow as tf; print('TensorFlow:', tf.__version__)"

echo.
echo ===== PyTorch + CUDA check =====
%PYTHON% -c "import torch; print('PyTorch:   ', torch.__version__); print('CUDA avail:', torch.cuda.is_available()); print('GPU name:  ', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO GPU DETECTED'); print('VRAM:      ', round(torch.cuda.get_device_properties(0).total_memory/1e9, 1), 'GB' if torch.cuda.is_available() else '')"

echo.
echo ===== HuggingFace Transformers =====
%PYTHON% -c "import transformers; print('Transformers:', transformers.__version__)"

echo.
pause
