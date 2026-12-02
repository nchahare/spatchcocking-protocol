"""Protocol step: check that the image, the mask, and the points line up.

Run from the working directory: python protocol/check_inputs.py
Runs the input check in scripts/check_inputs.py on the sample described in
protocol/sample.py, so that every protocol step is run from this folder.
"""
import subprocess
import sys

subprocess.run([sys.executable, "scripts/check_inputs.py"])
