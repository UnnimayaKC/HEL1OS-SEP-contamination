#====================================================================================================
#                              HEL1OS SEP contamination 
#
# Package For Downloading Data and Generating Flare List From GOES Suing Sunpy Fido Search
#
# Algorithm developed by Unnimaya K C
# Codes written by Unnimaya K C
# Version: V1.1
# Written: June 12, 2026
# Last updated: June 12,2026  
#
# Developed at Space Astronomy Group, U.R.Rao Satellite Centre, Indian Space Research Organisation
#
#====================================================================================================

from sunpy.net import Fido
from sunpy.net import attrs as a
from datetime import datetime
import pandas as pd

# Fido:
# SunPy's unified search interface used to query solar data services.
#
# attrs:
# Provides search attributes such as time ranges, event types,
# flare classes, observatory names, etc.


def get_goes_flare_list(
    start_date=None,
    end_date=None,
    min_class="C1.0",
    save_csv=True,
    output_file=None
):
    """
    Retrieve a list of GOES X-ray flares from the HEK database.

    The function queries the Heliophysics Event Knowledgebase (HEK)
    through SunPy and returns all GOES flares above a specified
    flare class within a given time range.

    Parameters
    ----------
    start_date : Start of the search interval.

        If None, the user will be prompted to enter the
        start day, month and year.

    end_date : End of the search interval.

        If None, the user will be prompted to enter the
        end day, month and year.

    min_class : By default "C1.0"
        Minimum GOES flare class to include in the search.
.

    save_csv : bool, optional
        If True, the resulting flare list is written to a CSV file.
        Default is True.

    output_file : str, optional
        Name of the output CSV file.

        If None, the default filename
        'GOES_combined.csv' is used.

    Returns
    -------
    pandas.DataFrame
        DataFrame containing:

        - event_starttime : Flare start time
        - event_peaktime  : Flare peak time
        - event_endtime   : Flare end time
        - fl_goescls      : GOES flare class
    """

    # Ask the user for the start date if it was not given
    if start_date is None:

        start_day = int(input("Enter start day: "))
        start_month = int(input("Enter start month: "))
        start_year = int(input("Enter start year: "))

        start_date = datetime(
            start_year,
            start_month,
            start_day
        )

    # Ask the user for the end date if it was not given
    if end_date is None:

        end_day = int(input("Enter end day: "))
        end_month = int(input("Enter end month: "))
        end_year = int(input("Enter end year: "))

        end_date = datetime(
            end_year,
            end_month,
            end_day
        )

    # If the user wants a CSV output, obtain the save location
    if output_file is None and save_csv:
        outfile_path = input("Enter the output file path: ")
        output_file = 'GOES_combined.csv'

    print(
        f"\nQuerying GOES flares from "
        f"{start_date} to {end_date} ..."
    )

    # Search HEK for flare events satisfying:
    # 1. Selected time range
    # 2. Event type = flare (FL)
    # 3. GOES class greater than the requested threshold
    # 4. Observatory = GOES
    result = Fido.search(
        a.Time(start_date, end_date),
        a.hek.EventType("FL"),
        a.hek.FL.GOESCls > min_class,
        a.hek.OBS.Observatory == "GOES"
    )

    # Exit the loop if no flares were found
    if len(result) == 0:
        print("No flare data found.")
        return pd.DataFrame()

    # Extract the HEK table from the search result
    hek_results = result["hek"]

    # Columns of interest for the final flare list
    columns = [
        "event_starttime",
        "event_peaktime",
        "event_endtime",
        "fl_goescls"
    ]

    # Keep only columns that actually exist in the returned table
    available_columns = [
        col for col in columns
        if col in hek_results.colnames
    ]

    # Convert the astropy table to a pandas DataFrame
    flare_df = hek_results[available_columns].to_pandas()

    # Sort events chronologically using flare start time
    if "event_starttime" in flare_df.columns:
        flare_df = flare_df.sort_values(
            "event_starttime"
        )

    # Save the flare list if requested
    if save_csv:
        flare_df.to_csv(
            outfile_path + output_file,
            index=False
        )

        print(
            f"Saved: "
            f"{outfile_path + output_file}"
        )

    print(f"Total flares found: {len(flare_df)}")

    return flare_df
