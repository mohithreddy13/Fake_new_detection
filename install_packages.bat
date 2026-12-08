@echo off
REM ============================================================
REM  Fake News Detection — One-click package installer
REM  Run this ONCE from any terminal (double-click or cmd).
REM  It installs everything into the project's own .venv.
REM ============================================================

SET PYTHON=c:\Projects\Fake_news_detection\.venv\Scripts\python.exe
SET PIP=%PYTHON% -m pip

echo.
echo ========================================================
echo  STEP 1/5 — Upgrading pip inside the venv
echo ========================================================
%PIP% install --upgrade pip

echo.
echo ========================================================
echo  STEP 2/5 — Core data + ML + viz packages
echo ========================================================
%PIP% install pandas numpy matplotlib seaborn scikit-learn nltk wordcloud tqdm ipykernel notebook jupyterlab nbformat

echo.
echo ========================================================
echo  STEP 3/5 — TensorFlow (CPU is fine for LSTM/BiLSTM)
echo ========================================================
%PIP% install tensorflow

echo.
echo ========================================================
echo  STEP 4/5 — PyTorch with CUDA 12.8 (RTX 3050 GPU)
echo  Official pytorch.org command for Windows + CUDA 12.8
echo ========================================================
%PIP% install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128

echo.
echo ========================================================
echo  STEP 5/5 — HuggingFace stack (DistilBERT)
echo ========================================================
%PIP% install transformers datasets accelerate

echo.
echo ========================================================
echo  VERIFICATION — checking CUDA
echo ========================================================
%PYTHON% -c "import torch; print('PyTorch version:', torch.__version__); print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None')"

echo.
echo ========================================================
echo  Registering the venv as a Jupyter kernel
echo ========================================================
%PYTHON% -m ipykernel install --user --name fake_news_venv --display-name "Python (Fake News)"

echo.
echo ============================================================
echo  ALL DONE! Open the notebook with:
echo  c:\Projects\Fake_news_detection\.venv\Scripts\jupyter.exe notebook
echo ============================================================
pause
