import os

from dotenv import load_dotenv
from setuptools import find_packages, setup

# read __version__ from rag_api/version.py without importing the whole package
main_ns = {}
with open(os.path.join("rag_api", "version.py")) as f:
    exec(f.read(), main_ns)

setup(name="rag_api", version=main_ns["__version__"], packages=find_packages())
