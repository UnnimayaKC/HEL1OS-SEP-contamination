#====================================================================================================
#                              HEL1OS SEP contamination 
#
# Package For Running The HEL1OS SEP detection & Cross-validation Algorithm
#
# Algorithm developed by Unnimaya K C
# Codes written by Unnimaya K C
# Version: V1.1
# Written: June 12,2026
# Last updated: June 23,2026  
#
# Developed at Space Astronomy Group, U.R.Rao Satellite Centre, Indian Space Research Organisation
#====================================================================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import os
import warnings
warnings.filterwarnings("ignore")
from datetime import datetime, timedelta
import math
from scipy import stats
from sklearn.linear_model import LinearRegression
import statistics
from scipy.signal import find_peaks
import matplotlib.gridspec as gridspec
from tqdm import tqdm
import sys

def confirm_continue(message):
    """
    Ask the user whether to continue or quit
    """
    while True:
        ans = input(
            f"\n{message}\n"
            "Press Enter to continue or type 'quit' to exit the pipeline: "
        ).strip().lower()

        if ans in ["quit", "q", "exit"]:
            print("\nQuitting pipeline as requested by user.")
            sys.exit(0)

        elif ans == "":
            return

# ------------------------------------------Inputs for running algorithm---------------------------------------# #
print('\n')
print('-------------------------HEL1OS SEP CONTAMINATION IDENTIFICATION PIPELINE----------------------------')
print("\n")
print('-------------------------User input for algorithm ----------------------------')
print("Disclaimer: The code has been tested and validated for HEL1OS CZT light curve data in 80-150 keV energy band and a temporal bin size of 60 seconds. \nFor operational purpose, users must give the same input parameters for reliable output. However to enable research, for example, varying detector, or binning, or energy bands, the options for user defined inputs have been provided.")
print("\n")
# Prompting the inputs from user
det = input('Choose the detector (czt/cdte) (Press enter to use default: czt): ').strip()

print("\n")

# Choose the default detector type
if det == "":
    det = "czt"

print(f"Detector selected: {det}")
confirm_continue("Are you satisfied with the selection of detector?")

print("\n")
binsize_input = input('Enter the temporal bin size in seconds (eg: 60) (Press enter to use default: 60): ').strip()

if binsize_input == "":
    binsize = "60S"
else:
    try:
        # Accept integer or decimal values
        binsize_seconds = round(float(binsize_input))

        # Prevent invalid values
        if binsize_seconds <= 0:
            print("Invalid bin size. Using default value: 60S")
            binsize_seconds = 60

        binsize = f"{binsize_seconds}S"

    except ValueError:
        print("Invalid input. Using default value: 60S")
        binsize = "60S"

# Choose the default binsize
if det == "":
    det = "czt"

print(f"Selected binsize: {binsize}")
confirm_continue("Are you satisfied with the selection of binsize?")

# The energy bands and corresponding HDU number
if det == "cdte":
    print("\n")
    print("Energy band for CdTe detector")
    print("\n")
    print("5-20 keV")
    print("20-30 keV")
    print("30-40 keV")
    print("40-60 keV")
    print('\n')

    # Select the energy bands
    energy_range = input('Select the energy band (eg: 40-60) (Press Enter to use default energy band of cdte: 40-60): ').strip()
    if energy_range == "":
        energy_range = "40-60"
else:	
    print("\n")
    print("Energy bands for CZT detector")
    print("\n")
    print("20-40 keV")
    print("40-60 keV")
    print("60-80 keV")
    print("80-150 keV")
    print('\n')
    # Select the energy bands
    energy_range = input('Select the energy band (eg: 80-150) (Press Enter to use default energy band of czt: 80-150): ').strip()
    if energy_range == "":
        energy_range = "80-150"
print("\n")

print(f"Selected energy band: {energy_range} keV")
confirm_continue("Are you satisfied with the selection of energy band?")

if det == "cdte":
    if energy_range == "5-20":
        hdul_numb = 1
    elif energy_range == "20-30":
        hdul_numb = 2
    elif energy_range == "30-40":
        hdul_numb = 3
    elif energy_range == "40-60":
        hdul_numb = 4
else: 
    if energy_range == "20-40":
        hdul_numb = 1
    elif energy_range == "40-60":
        hdul_numb = 2
    elif energy_range == "60-80":
        hdul_numb = 3
    elif energy_range == "80-150":
        hdul_numb = 4							

# Output path to save the outputs
print('\n')
def get_output_path():
    while True:
        output_path = input('Enter the output path (eg: /home/unnimaya/hlsprod/Final_code/): ').strip()
        if output_path:
            return output_path
        else:
            print("Output path cannot be empty. Please try again.")

# Usage
out_path = get_output_path()
#out_path = input('Enter the output path (eg: /home/unnimaya/hlsprod/Final_code/): ')

# Output files will be saved in results folder in the output path
savedir = out_path + "results/"
os.makedirs(savedir, exist_ok=True)

# Use downloaded GOES flarelist csv file path
def get_flare_path():
    while True:
        flare_path = input('Enter the directory containing GOES flare list (eg: /home/unnimaya/hlsprod/Final_code/GOES_Flarelist/): ').strip()
        if flare_path:
            return flare_path
        else:
            print("Flare list path cannot be empty. Please try again.")

print('\n')
goes_flarelist = get_flare_path()
#goes_flarelist = input('Enter the directory containing GOES flare list (eg: /home/unnimaya/hlsprod/Final_code/GOES_Flarelist/): ')

# # ------------------------------------------Step 1: Data Preprocessing---------------------------------------# #
print("\n")
print('-------------------------Module 1: HEL1OS data preprocessing----------------------------')
print("Generate a combined HEL1OS light curve from Detector-1 and Detector-2 FITS files for user-selected years and months and save the output as a csv file. The HEL1OS light curve data and GOES flare list are inputs to run the SEP detection algorithm")
# Data Preprocessing
from HEL1OS_preprocessing import generate_lightcurve

# Generating the lightcurve with user-provided inputs
lc_data = generate_lightcurve(
    det=det,
    binsize=binsize,
    hdul_numb=hdul_numb,
    output_path=savedir)

print("\n")
confirm_continue("HEL1OS data preprocessing module completed. Continue to SEP contamination algorithm?")    
print('\n')
print('-------------------------Module 2: SEP contamination algorithm ----------------------------')  
print("This module identifies long-duration SEP-induced contamination periods in HEL1OS hard X-ray light curve. This module involves a total of 16 steps. This module is initiated by loading the HEL1OS light curve data and GOES flare list.")  
# Data Preprocessing
from HEL1OS_SEP_detection import sep_contamination

sep_file = sep_contamination(det=det, binsize=binsize, energy_range=energy_range, data=lc_data, flare_path=goes_flarelist, savedir=savedir)

print('\n')
ask_CrossValidation = input("SEP catalog generated. Continue to cross-validation (yes/no)? ")
print('\n')
if ask_CrossValidation.lower() == "no":
    sys.exit(0)

if ask_CrossValidation.lower() == "yes":
    print('-------------------------Module 3: Load ASPEX/STEPS IM and PS_Outer data ----------------------------')
    print("This module reads Level-2 ASPEX/STEPS Intermediate (IM) and Parker Spiral Outer (PS_Outer) CDF files and combines them into pandas DataFrames.The user can choose the desired energy channel, and the corresponding flux values are extracted from all available CDF files in the specified directory.")
    print('\n')
    print('-------------------------User input for cross-validation ----------------------------')
    print('\n')
    from STEPS_load_data import (load_steps_im, load_steps_psouter)
    print('#--------------------------------------------------#')
    #print('Press Enter to skip IM data')
    im_dir = input('Enter the path of directory containing IM CDF data (eg: /home/unnimaya/hlsprod/steps_im/): ').strip()

    if im_dir:
        steps_im = load_steps_im(im_dir)
    else:
        steps_im = None

    print('\n')
    print('#--------------------------------------------------#')
    #print('Press Enter to skip PS_Outer data')
    ps_dir = input('Enter the path of directory containing PS_Outer CDF data (eg: /home/unnimaya/hlsprod/steps_ps/): ').strip()

    if ps_dir:
        steps_ps = load_steps_psouter(ps_dir)
    else:
        steps_ps = None

    #im_available = (steps_im is not None and len(steps_im)>0)
    #ps_available = (steps_ps is not None and len(steps_ps)>0)

    #if not im_available and not ps_avaialble:
    #    print("No IM or PS_Outer data available")
    #    return
    if steps_im is None and steps_ps is None:
        raise ValueError("At least one of IM or PS_Outer data must be provided.")

    print('\n')

    print('-------------------------Module 4: SEP contamination cross-validation ----------------------------')
    print("Cross-validate HEL1OS SEP-contaminated intervals using ASPEX/STEPS particle measurements.For each SEP interval identified from HEL1OS, the function searches for particle flux enhancements within the same time range.")

    from Cross_validation import validation

    cross_validation_result = validation(sep_events=sep_file, helios_data=lc_data, savedir=savedir, steps_im=steps_im, steps_ps=steps_ps)
    print('\n')
    print('-------------------------PIPELINE DONE----------------------------')
else:    
    print('-------------------------PIPELINE DONE----------------------------')
