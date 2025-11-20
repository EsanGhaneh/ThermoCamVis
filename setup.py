from setuptools import setup, find_packages

setup(
    name="SurfTempAnalyzer",
    version="0.1.0",
    packages=find_packages(),
    install_requires=[
        "numpy",
        "pandas",
        "matplotlib",
        "scikit-learn",
        "torch",
        "opencv-python",
        "tqdm"
    ],
    author="Antigravity",
    description="A package for history-dependent surface temperature analysis.",
)
