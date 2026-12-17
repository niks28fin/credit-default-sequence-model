import sys
import numpy, pandas, sklearn, lightgbm, torch, shap, captum, mlflow, fastapi

print("python  ", sys.version.split()[0])
for m in [numpy, pandas, sklearn, lightgbm, torch, shap, captum, mlflow, fastapi]:
    print(f"{m.__name__:<9}", m.__version__)

print("CUDA available:", torch.cuda.is_available())
print("MPS (Apple GPU):", getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())

x = torch.randn(3, 4)
print("torch test:", (x @ x.T).shape)