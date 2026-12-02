from setuptools import setup, find_packages

setup(
    name="pprep",
    version="0.1.0",
    description="Biblioteca local de pre-processamento para experimentos",
    author="Anderson Lucas",
    packages=find_packages(),
    include_package_data=True,
    install_requires=[
        "numpy",
        "pandas",
        "PyYAML",
        "scikit-learn",
    ],
    python_requires=">=3.10",
)