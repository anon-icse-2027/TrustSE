"""
TrustSE: Trustworthy AI-Assisted Software Engineering
Submitted to ICSE 2027 Research Track

setup.py carries *minimum-version* constraints only.
For exact reproducible installs use:
    pip install -r requirements.txt   (pinned dev environment)
    pip install -r requirements-frozen.txt  (pip freeze snapshot)
"""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as f:
    long_description = f.read()

# Minimum versions the code is known to work with.
# Do NOT use == here — that turns install_requires into a conflict generator.
INSTALL_REQUIRES = [
    # Core scientific
    "numpy>=1.24",
    "scipy>=1.10",
    "pandas>=2.0",
    "scikit-learn>=1.4.1",

    # Code analysis
    "radon>=5.1",
    "bandit>=1.7",
    "pygments>=2.14",

    # LLM / API  (0.40+ fixes httpx 0.28 proxies incompatibility)
    "anthropic>=0.40.0",
    "httpx>=0.28.0",

    # Statistical testing
    "pingouin>=0.5",
    "statsmodels>=0.14",

    # Dataset / repo mining
    "gitpython>=3.1",
    "requests>=2.28",
    "tqdm>=4.64",

    # CLI / config / logging
    "click>=8.0",
    "rich>=13.0",
    "loguru>=0.6",
    "pyyaml>=6.0",
    "python-dotenv>=1.0",
    "joblib>=1.2",
]

setup(
    name="trustse",
    version="1.0.0",
    author="Anonymous",
    author_email="anonymous@icse2027.org",
    description="TrustSE: Unified framework for trustworthy AI-assisted software engineering",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://anonymous.4open.science/r/trustse",
    packages=find_packages(exclude=["tests*", "experiments*", "baselines*"]),
    python_requires=">=3.9",
    install_requires=INSTALL_REQUIRES,
    extras_require={
        "dev": [
            "pytest>=7.0",
            "pytest-cov>=4.0",
            "black",
            "isort",
            "mypy",
        ],
        "viz": [
            "matplotlib>=3.7",
            "seaborn>=0.12",
            "plotly>=5.0",
        ],
        "embeddings": [
            # Optional: CodeBERT for semantic scoring (D2 embedding mode)
            "sentence-transformers>=2.6",
            "transformers>=4.35",
            "torch>=2.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "trustse-score=trustse.trustscore.scorer:cli_score",
            "trustse-test=trustse.metatest.test_generator:cli_test",
            "trustse-eval=trustse.evaluation.rq1_eval:cli_eval",
        ]
    },
    classifiers=[
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "License :: OSI Approved :: MIT License",
        "Topic :: Software Development :: Quality Assurance",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
)
