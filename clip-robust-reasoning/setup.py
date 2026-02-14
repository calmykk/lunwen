from setuptools import setup, find_packages

setup(
    name="clip-robust-reasoning",
    version="0.1.0",
    packages=find_packages(),
    install_requires=[
        "torch>=1.12.0",
        "torchvision>=0.13.0",
        "ftfy",
        "regex",
        "tqdm",
        "numpy",
        "pandas",
        "scikit-learn",
        "matplotlib",
        "seaborn",
        "Pillow",
        "pyyaml",
    ],
    author="Your Name",
    description="Robust Zero-Shot Transfer and Evidence-Consistent Visual Reasoning for CLIP",
    python_requires=">=3.8",
)
