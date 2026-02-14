from setuptools import setup, find_packages
import os
from dotenv import load_dotenv

load_dotenv()

setup(name = "rag_api", version=os.getenv("API_VERSION"), packages = find_packages())