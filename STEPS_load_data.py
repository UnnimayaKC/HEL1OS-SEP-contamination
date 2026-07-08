#====================================================================================================
#                              HEL1OS SEP contamination 
#
# Package For Reading APSEX/STEPS Data For HEL1OS SEP Cross-validation
#
# Algorithm developed by Unnimaya K C
# Codes written by Unnimaya K C
# Version: V1.1
# Written: June 12, 2026
# Last updated: June 23,2026  
#
# Developed at Space Astronomy Group, U.R.Rao Satellite Centre, Indian Space Research Organisation
#
#====================================================================================================


"""
ASPEX/STEPS Data Loader

This module reads Level-2 ASPEX/STEPS Intermediate (IM) and
Parker Spiral Outer (PS_Outer) CDF files and combines them
into a single pandas DataFrame.

The user can choose the desired energy channel, and the
corresponding flux values are extracted from all available
CDF files in the specified directory.
"""



import os
import glob
import numpy as np
import pandas as pd
from spacepy import pycdf





def load_steps_im(cdf_dir):
    """
    Read and combine ASPEX/STEPS Intermediate (IM) CDF files.

    All IM files present in the specified directory are read,
    sorted chronologically, and combined into a single DataFrame.
    The user is prompted to select one of the available energy
    channels.

    Parameters
    ----------
    cdf_dir : str
        Directory containing Level-2 IM CDF files.

    Returns
    -------
    pandas.DataFrame
        DataFrame containing:

        - UTC  : Observation timestamp
        - Flux : Particle flux corresponding to the selected
                 energy channel
    """

    print('#-----------------------------------------------------------#')
    print('For IM data: 11 energy bins')
    print('\n')
    print('Channel 0: Flux_0.25-0.33 MeV')
    print('Channel 1: Flux_0.33-0.44 MeV')
    print('Channel 2: Flux_0.44-0.58 MeV')
    print('Channel 3: Flux_0.58-0.77 MeV')
    print('Channel 4: Flux_0.77-1.01 MeV')
    print('Channel 5: Flux_1.01-1.34 MeV')
    print('Channel 6: Flux_1.34-1.78 MeV')
    print('Channel 7: Flux_1.77-2.35 MeV')
    print('Channel 8: Flux_2.34-3.11 MeV')
    print('Channel 9: Flux_3.10-4.11 MeV')
    print('Channel 10: Flux_4.11-5.43 MeV')
    print('\n')

    print('Step 1: Reading IM CDF files from the specified directory')
    print('\n')
    print('#-----------------------------------------------------------#')

    print('Skip input and press Enter to use the default channel number')
    print('\n')

    channel = input('Enter the energy channel for IM data (0 to 10): ')

    if channel == "":
        print('No channel number provided. Setting default to 10.')
        channel = 10

    channel = int(channel)

    if channel < 0 or channel > 10:
        print('Invalid channel number provided. Setting default to 10.')
        channel = 10

    print('\n')
    print('#-----------------------------------------------------------#')

    # Find all IM CDF files in the directory and sort them by filename
    files = sorted(
        glob.glob(
            os.path.join(cdf_dir, "*_L2_IM_*.cdf")
        )
    )

    all_epoch = []
    all_flux = []
    total_files = len(files)
    # Read each file and append its contents to a common list
    for idx,file in enumerate(files,start=1):

        print(
        f"Reading IM file "
        f"{idx}/{total_files}: "
        f"{os.path.basename(file)}")

        with pycdf.CDF(file) as cdf:

            epoch = cdf["Epoch"][:]
            flux = cdf["IM_allspecies"][:]

            all_epoch.append(epoch)
            all_flux.append(flux)

    # Combine all files into a single continuous array
    all_epoch = np.concatenate(all_epoch)
    all_flux = np.concatenate(all_flux)

    # Sort data chronologically in case files overlap
    idx = np.argsort(all_epoch)

    all_epoch = all_epoch[idx]
    all_flux = all_flux[idx]

    print('#-----------------------------------------------------------#')
    print('\n')
    print('All IM files have been read and combined into DataFrame: steps_im')

    return pd.DataFrame({
        "UTC": pd.to_datetime(all_epoch),
        "Flux": all_flux[:, channel]
    })


def load_steps_psouter(cdf_dir):
    """
    Read and combine ASPEX/STEPS Parker Spiral Outer (PS_Outer)
    CDF files.

    All PS_Outer files present in the specified directory are read,
    sorted chronologically, and combined into a single DataFrame.
    The user is prompted to select one of the available energy
    channels.

    Parameters
    ----------
    cdf_dir : str
        Directory containing Level-2 PS_Outer CDF files.

    Returns
    -------
    pandas.DataFrame
        DataFrame containing:

        - UTC  : Observation timestamp
        - Flux : Particle flux corresponding to the selected
                 energy channel
    """

    print('\n')
    print('#-----------------------------------------------------------#')
    print('For PS_Outer data: 11 energy bins')
    print('\n')

    print('Channel 0: Flux_0.25-0.33 MeV')
    print('Channel 1: Flux_0.33-0.45 MeV')
    print('Channel 2: Flux_0.45-0.60 MeV')
    print('Channel 3: Flux_0.60-0.79 MeV')
    print('Channel 4: Flux_0.79-1.06 MeV')
    print('Channel 5: Flux_1.06-1.42 MeV')
    print('Channel 6: Flux_1.42-1.89 MeV')
    print('Channel 7: Flux_1.89-2.53 MeV')
    print('Channel 8: Flux_2.52-3.38 MeV')
    print('Channel 9: Flux_3.37-4.50 MeV')
    print('Channel 10: Flux_4.50-6.01 MeV')
    print('\n')

    print('Step 2: Reading PS_Outer CDF files from the specified directory')
    print('\n')

    print('Skip input and press Enter to use the default channel number')

    channel = input('Enter the energy channel for PS data (0 to 10): ')

    if channel == "":
        print('No channel number provided. Setting default to 10.')
        channel = 10

    channel = int(channel)

    if channel < 0 or channel > 10:
        print('Invalid channel number provided. Setting default to 10.')
        channel = 10

    print('\n')
    print('#-----------------------------------------------------------#')

    # Find all PS_Outer files in the directory
    files = sorted(
        glob.glob(
            os.path.join(cdf_dir, "*_L2_PS_*.cdf")
        )
    )

    all_epoch = []
    all_flux = []
    total_files = len(files)
    # Read each file and collect the time and flux arrays
    for idx,file in enumerate(files,start=1):
        print(
        f"Reading PS file "
        f"{idx}/{total_files}: "
        f"{os.path.basename(file)}")

        with pycdf.CDF(file) as cdf:

            epoch = cdf["Epoch"][:]
            flux = cdf["PS_Outer_allspecies"][:]

            all_epoch.append(epoch)
            all_flux.append(flux)

    # Merge all files into a single dataset
    all_epoch = np.concatenate(all_epoch)
    all_flux = np.concatenate(all_flux)

    # Ensure observations are ordered by time
    idx = np.argsort(all_epoch)

    all_epoch = all_epoch[idx]
    all_flux = all_flux[idx]

    print('#-----------------------------------------------------------#')
    print('\n')
    print('All PS_Outer files have been read and combined into DataFrame: steps_ps')
    print('\n')
    print('#-----------------------------------------------------------#')

    return pd.DataFrame({
        "UTC": pd.to_datetime(all_epoch),
        "Flux": all_flux[:, channel]
    })
