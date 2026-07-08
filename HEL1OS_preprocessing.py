#====================================================================================================
#                              HEL1OS SEP contamination 
#
# Package For HEL1OS Level-1 Data Preprocessing For SEP Identification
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



import os
import numpy as np
import glob
import pandas as pd
from astropy.io import fits
from astropy.time import Time
from tqdm import tqdm
import sys
def generate_lightcurve(det, binsize, hdul_numb, output_path=None):
    """
    Generate a combined HEL1OS light curve from Detector-1 and Detector-2
    FITS files for user-selected years and months.

    The function searches the HEL1OS archive, reads the requested light curve
    files in FITS format, combines observations from the selected time period,
    rebins the data to the specified time resolution (by deafult 60 seconds),
    merges  Detector-1 and Detector-2 count rates. The function also propagates 
    statistical uncertainties, and optionally saves the final light curve as a 
    CSV file.

    Parameters
    ----------
    det : str
        Detector type to be processed.

        Supported values:
        - 'cdte' : CdTe detector light curves
        - 'czt'  : CZT detector light curves

    binsize : str
        Time bin size used for resampling the light curve.
        Default valus is '60S'
        Examples:
        - '60S'   : 60-second bins
        - '300S'  : 5-minute bins


    hdul_numb : int
        HDU extension number containing the desired energy band.

        For CdTe:
        - 1 : 5–20 keV
        - 2 : 20–30 keV
        - 3 : 30–40 keV
        - 4 : 40–60 keV

        For CZT:
        - 1 : 20–40 keV
        - 2 : 40–60 keV
        - 3 : 60–80 keV
        - 4 : 80–150 keV

    output_path : str, optional
        Directory where the final CSV file will be saved.
        If None, the light curve is returned as a DataFrame without
        writing any file to disk.

    Returns
    -------
    pandas.DataFrame
        Combined rebinned light curve containing:

        - Time (UTC) : Time stamp of each bin
        - Count rate : Sum of Detector-1 and Detector-2 count rates
        - Stat error : Propagated statistical uncertainty
    """
    
    def confirm_continue(message):
        """
        Ask the user whether to continue or quit
        """
        while True:
            ans = input(
                f"\n{message}\n"
                "Press Enter to continue or type 'quit' to exit the pipleline: "
            ).strip().lower()

            if ans in ["quit", "q", "exit"]:
                print("\nQuitting pipeline as requested by user.")
                sys.exit(0)

            elif ans == "":
                return
    # Base directory containing HEL1OS yearly folders
    # Example structure:
    # hlsprod/
    # ├── 2024/
    # ├── 2025/
    path = '/home/../hlsprod/'

    # Allow user to provide one or more years
    years_input = input(
        "\nEnter year(s).\n"
        "Examples:\n"
        "  2025\n"
        "  2024,2025\n"
        "Years: "
    ).strip()
    
    print(f"Selected years: {years_input}")
    confirm_continue("Are you satisfied with the selection of year?")

    years = [y.strip() for y in years_input.split(",") if y.strip()]

    # Lists that will collect all matching FITS files
    # across all selected years/months
    dirs_det1 = []
    dirs_det2 = []

    for year in years:

        year_path = os.path.join(path, year)

        # Skip years that are not available
        if not os.path.isdir(year_path):
            print(f"WARNING: Year '{year}' is not available. Skipping...")
            continue

        # For each selected year, allow either:
        # *  -> all months
        # 1,2,3 -> selected months
        months_input = input(
            f"\nEnter month number(s) for year {year} "
            "(1-12 separated by commas. 1 means Jan, 2 means Feb etc).\n"
            "Enter * for all months: "
        ).strip()
        print('\n')
        print(f"Selected month: {months_input} of {year}")
        confirm_continue("Are you satisfied with the selection of month?")

        # Select all months if user enters *
        if months_input == "*":
            month_numbers = list(range(1, 13))
        else:
            month_numbers = []
            

            for m in months_input.split(","):
                m = m.strip()

                if not m.isdigit():
                    print(
                        f"WARNING: '{m}' is not a valid month number. Skipping..."
                    )
                    continue

                m = int(m)

                if m < 1 or m > 12:
                    print(
                        f"WARNING: Month {m} is outside the range 1-12. "
                        "Skipping..."
                    )
                    continue

                month_numbers.append(m)

        # Search the requested months for detector FITS files
        for month in month_numbers:

            month_folder = f"{month:02d}"
            month_path = os.path.join(year_path, month_folder)

            if not os.path.isdir(month_path):
                print(
                    f"WARNING: Data for month {month} ({month_folder}) "
                    f"is not available in year {year}. Skipping..."
                )
                continue

            # Detector-1 light curve files
            pattern_det1 = os.path.join(
                month_path,
                "*",
                "HLS_*_lev1_V111",
                det,
                f"lightcurve_{det}1.fits"
            )

            # Detector-2 light curve files
            pattern_det2 = os.path.join(
                month_path,
                "*",
                "HLS_*_lev1_V111",
                det,
                f"lightcurve_{det}2.fits"
            )

            dirs_det1.extend(glob.glob(pattern_det1))
            dirs_det2.extend(glob.glob(pattern_det2))
    print(f"\n{det}-1 : {len(dirs_det1)} FITS files")
    print(f"{det}-2 : {len(dirs_det2)} FITS files")
    # Stop if nothing was found
    if len(dirs_det1) == 0 and len(dirs_det2) == 0:
        raise ValueError(
            "No FITS files found for the selected year/months."
        )

    print('\n')
    

    def read(fits_file):

        all_data = []

        for file in tqdm(fits_file,desc="Reading FITS files",unit="file"):
            with fits.open(file) as hdul:

                # Select the required HDU corresponding
                # to the requested energy band
                data = hdul[hdul_numb].data

                # Extract columns from the FITS table
                time_array = data['MJD']
                counts_array = data['CTR']
                counts_err = data['STAT_ERR']

                # Convert Modified Julian Date to UTC datetime
                times = Time(time_array, format='mjd').to_datetime()

                df = pd.DataFrame({
                    'Time (UTC)': times,
                    'Count rate': counts_array,
                    'Stat error': counts_err
                })

                all_data.append(df)

        # Combine all observations into a single dataframe
        lc_df = pd.concat(all_data, ignore_index=True)

        # Ensure data are ordered in time
        lc_df.sort_values('Time (UTC)', inplace=True)

        return lc_df

    # Read detector-1 and detector-2 independently
    det1 = read(dirs_det1)
    det2 = read(dirs_det2)

    # Convert bin size string (e.g. '60s', '300s')
    # into total seconds for error propagation
    bin_seconds = pd.Timedelta(binsize).total_seconds()
    print('\n')
    print(f'Rebinning data from {det}-1 and {det}-2 to {binsize}')
    # Rebin detector-1 light curve
    rebin_det1 = (
        det1.set_index('Time (UTC)')
        .resample(binsize)
        .agg({
            "Count rate": "sum",

            # Combine statistical errors in quadrature
            "Stat error": lambda x: np.sqrt(np.sum(x**2)) / bin_seconds
        })
        .reset_index()
    )

    # Rebin detector-2 light curve
    rebin_det2 = (
        det2.set_index('Time (UTC)')
        .resample(binsize)
        .agg({
            "Count rate": "sum",
            "Stat error": lambda x: np.sqrt(np.sum(x**2)) / bin_seconds
        })
        .reset_index()
    )

    # Determine energy range from detector type
    # and HDU number
    if det == 'cdte':
        if hdul_numb == 1:
            energy_range = '5to20keV'
        elif hdul_numb == 2:
            energy_range = '20to30keV'
        elif hdul_numb == 3:
            energy_range = '30to40keV'
        else:
            energy_range = '40to60keV'

    elif det == 'czt':
        if hdul_numb == 1:
            energy_range = '20to40keV'
        elif hdul_numb == 2:
            energy_range = '40to60keV'
        elif hdul_numb == 3:
            energy_range = '60to80keV'
        else:
            energy_range = '80to150keV'

    # Keep only time bins common to both detectors
    merged = pd.merge(
        rebin_det1,
        rebin_det2,
        on="Time (UTC)",
        how="inner",
        suffixes=("_Det1", "_Det2")
    )

    # Total count rate is the sum of both detectors
    merged["Count rate"] = (
        merged["Count rate_Det1"] +
        merged["Count rate_Det2"]
    )

    # Combine detector errors in quadrature
    err1 = merged["Stat error_Det1"]
    err2 = merged["Stat error_Det2"]

    merged["Stat error"] = np.sqrt(err1**2 + err2**2)

    # Remove intermediate detector-specific columns
    columns_to_drop = [
        'Count rate_Det1',
        'Count rate_Det2',
        'Stat error_Det1',
        'Stat error_Det2'
    ]

    merged = merged.drop(columns=columns_to_drop)
    df_prep =  merged[merged['Count rate'] != 0]
    df_prep['Count rate'] = df_prep['Count rate']/bin_seconds
    # Save final light curve if an output directory is provided
    if output_path is not None:
        outfile = (
            output_path +
            f"HEL1OS_{det}_{energy_range}_{binsize}.csv"
        )
        print('\n')
        df_prep.to_csv(outfile, index=False)
        print(f"Saved: {outfile}")
    #print('\n')
    print('Light curve data saved as csv file in output directory')


    return df_prep
print("#-----------------------------------------------------------------------------------#")
