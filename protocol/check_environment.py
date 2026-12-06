"""Protocol step 2: check that the environment works.

Run from the working directory: python protocol/check_environment.py
Runs the environment check in notebooks/00_environment.py, so that every
protocol step is run from this folder.
"""
import subprocess
import sys

subprocess.run([sys.executable, "notebooks/00_environment.py"])
