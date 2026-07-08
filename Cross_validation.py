
"""
HEL1OS SEP Cross-Validation Module

This module cross-validates SEP-contaminated periods identified
from HEL1OS hard X-ray observations using particle measurements
from ASPEX/STEPS Intermediate (IM) and Parker Spiral Outer
(PS_Outer) datasets.

The procedure:

1. Read IM and/or PS_Outer particle flux data.
2. Read HEL1OS SEP contamination catalogue.
3. Search for significant particle-flux enhancements during
   each HEL1OS SEP interval.
4. Validate SEP contamination periods using IM, PS_Outer,
   or both datasets.
5. Generate summary tables and validation plots.

Either IM data, PS_Outer data, or both can be supplied.
"""


import os
import numpy as np
import pandas as pd
import statistics
from scipy.signal import find_peaks
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.dates as mdates
import sys




def validation(sep_events, helios_data,savedir,steps_im,steps_ps):
    if len(sep_events) == 0:
        print("No SEP events available for cross-validation.")
        sys.exit(0)

    # Convert 'Start (UTC)' and 'End (UTC)' to datetime
    sep_events['Start (UTC)'] = pd.to_datetime(sep_events['Start (UTC)'])
    sep_events['End (UTC)'] = pd.to_datetime(sep_events['End (UTC)'])

    def cross_validation(dataframe, source):
        """
        Cross-validate HEL1OS SEP-contaminated intervals using
        ASPEX/STEPS particle measurements.

        For each SEP interval identified from HEL1OS, the function
        searches for particle flux enhancements within the same
        time range. Peaks are detected using scipy.signal.find_peaks
        and compared against a threshold defined as three times
        the background level.

        Parameters
        ----------
        dataframe : pandas.DataFrame
            Particle flux dataframe containing:

            - UTC
            - Flux

            obtained from either IM or PS_Outer observations.

        source : str
            Data source identifier.

            Accepted values:

            - "im"
            - "ps"

        Returns
        -------
        pandas.DataFrame
            Validation results for all SEP intervals.

            IM output columns:

            - HEL1OS Event Start
            - HEL1OS Event End
            - IM Peaks detected
            - IM Peak begin

            PS output columns:

            - HEL1OS Event Start
            - HEL1OS Event End
            - PS Peaks detected
            - PS Peak begin
        """
        if dataframe is None or len(dataframe) == 0:
            print(f"No {source.upper()} data available.")
            return None
        # Use the mode of the particle flux distribution as a simple
        # estimate of the background particle environment
        flux = dataframe['Flux'].dropna()
        flux = flux[flux!=0]
        if len(flux) == 0:
            print(f"No valid {source.upper()} flux data.")
            return None
        
        background_level = statistics.mode(np.round(flux,2))
        
        # Search for significant particle enhancements inside the
        # HEL1OS SEP contamination interval

        def peak_identify(df, flux_col, min_peak_height=None, min_peak_distance=None):
            """
            Detect particle flux peaks within a selected interval.
            The scipy find_peaks routine is used to identify local
            maxima satisfying the specified height and distance
            constraints.

            Parameters
            ----------
            df : pandas.DataFrame
                Particle flux dataframe.
            
            flux_col : str
                Name of the flux column.

            min_peak_height : float, optional
                Minimum peak height required for detection.

            min_peak_distance : int, optional
                Minimum separation between consecutive peaks.

            Returns
            -------
            pandas.DataFrame
                Dataframe containing:

                - Peak time
                - Peak flux
            """
        
            peaks, _ = find_peaks(df[flux_col], height=min_peak_height, distance=min_peak_distance)
            peak_data = pd.DataFrame({
                'Peak time': df['UTC'].iloc[peaks],
                'Peak flux': df[flux_col].iloc[peaks]})
            return peak_data

        results = []
        all_peaks = pd.DataFrame(columns=["Peak time", "Peak flux", "Start", "End"])
        total_events = len(sep_events)
        for idx,(_, row) in enumerate(sep_events.iterrows(),start=1):
            print(
            f"\nValidating SEP event "
            f"{idx}/{total_events}")
            start, end = row["Start (UTC)"], row["End (UTC)"]
            duration = row['Duration (days)']
            mask = (dataframe["UTC"] >= start) & (dataframe["UTC"] <= end)
            dataframe_interval = dataframe.loc[mask]
            if dataframe_interval.empty:
                if source == 'im':
                    results.append({'HEL1OS Event Start': start,
                                  'HEL1OS Event End': end,
                                  'IM Peaks detected': 'No',
                                  'IM Peak begin': None})
                elif source == 'ps':
                    results.append({'HEL1OS Event Start': start,
                                  'HEL1OS Event End': end,
                                  'PS Peaks detected': 'No',
                                  'PS Peak begin': None})
                continue

            peak_data = peak_identify(
                dataframe_interval,
                flux_col='Flux',
                min_peak_height=3 * background_level,
                min_peak_distance=1)
                
            # Compute a simple activity score based on the number of
            # detected peaks normalized by event duration
            n_peaks = len(peak_data)
            peak_score = (n_peaks*10)/(60*24*duration)*100
            if peak_score > 15:
                peak_begin = peak_data["Peak time"].min()
                if source == 'im':
                    results.append({'HEL1OS Event Start': start, 'HEL1OS Event End': end, 
                                  'IM Peaks detected': 'Yes', 'IM Peak begin': peak_begin})
                    peak_data["Start"] = start
                    peak_data["End"] = end
                    all_peaks = pd.concat([all_peaks, peak_data], ignore_index=True)
                elif source == 'ps':
                    results.append({'HEL1OS Event Start': start, 'HEL1OS Event End': end,
                                  'PS Peaks detected': 'Yes', 'PS Peak begin': peak_begin})
                    peak_data["Start"] = start
                    peak_data["End"] = end
                    all_peaks = pd.concat([all_peaks, peak_data], ignore_index=True)
            else:
                if source == 'im':
                    results.append({'HEL1OS Event Start': start, 'HEL1OS Event End': end,
                                  'IM Peaks detected': 'No', 'IM Peak begin': None})
                elif source == 'ps':
                    results.append({'HEL1OS Event Start': start, 'HEL1OS Event End': end,
                                  'PS Peaks detected': 'No', 'PS Peak begin': None})

        result_dataframe = pd.DataFrame(results)
        return result_dataframe
        

    result_im = None
    result_ps = None

    if steps_im is not None:
        result_im = cross_validation(steps_im, 'im')

    if steps_ps is not None:
        result_ps = cross_validation(steps_ps, 'ps')


    # Combine IM and PS_Outer validation results to determine
    # whether the HEL1OS SEP interval is independently supported
    # by particle measurements
    validation_score = []

    for i in range(len(sep_events)):

        if result_im is not None and result_ps is not None:

            if (result_im['IM Peaks detected'][i] == 'Yes' and
                result_ps['PS Peaks detected'][i] == 'Yes'):
                validation_score.append(
                    'Enhancement observed in IM and PS_outer'
                )

            elif (result_im['IM Peaks detected'][i] == 'Yes' and
                  result_ps['PS Peaks detected'][i] == 'No'):
                validation_score.append(
                    'Enhancement observed in IM only'
                )

            elif (result_im['IM Peaks detected'][i] == 'No' and
                  result_ps['PS Peaks detected'][i] == 'Yes'):
                validation_score.append(
                    'Enhancement observed in PS_outer only'
                )

            else:
                validation_score.append(
                    'Enhancement not observed in IM and PS_outer'
                )

        elif result_im is not None:

            if result_im['IM Peaks detected'][i] == 'Yes':
                validation_score.append(
                    'Enhancement observed in IM'
                )
            else:
                validation_score.append(
                    'Enhancement not observed in IM'
                )

        elif result_ps is not None:

            if result_ps['PS Peaks detected'][i] == 'Yes':
                validation_score.append(
                    'Enhancement observed in PS_outer'
                )
            else:
                validation_score.append(
                    'Enhancement not observed in PS_outer'
                )

    dict = {'SEP event start': sep_events['Start (UTC)'], 'SEP event end': sep_events['End (UTC)'], 'Cross-validation outcome': validation_score}

    output = pd.DataFrame(dict)

    print('-----------------------------------------------------------------------------------------')
    print('\n')
    print('\n')
    print('Cross Validation Output')
    print('-----------------------------------------------------------------------------------------')
    print('\n')
    print(output)
    print('\n')
    print('-----------------------------------------------------------------------------------------')


    # Plotting
    overall_start = sep_events['Start (UTC)'].min() - pd.Timedelta(days=1)
    overall_end = sep_events['End (UTC)'].max() + pd.Timedelta(days=1)

    
    ask_individual_plots = input("Do you want plots for individual events? (yes/no): ")
    ask_save_individual = input(f"Do you want to save individual event plots? (yes/no): ")

    if ask_individual_plots.lower() == 'yes':
        for _, row in sep_events.iterrows():
            start, end = row["Start (UTC)"], row["End (UTC)"]
            event_start = start - pd.Timedelta(days=1.5)
            event_end = end + pd.Timedelta(days=1.5)
            duration_days = (event_end - event_start).total_seconds()/86400
            n_ticks = 10
            p = max(1, round(duration_days/n_ticks))
            # Create the figure and grid
            fig = plt.figure(figsize=(10, 9))
            fs = 17
            c = 1.09
            n_panels = 1
            if steps_im is not None:
                n_panels += 1
            if steps_ps is not None:
                n_panels += 1

            gs = gridspec.GridSpec(n_panels,1,hspace=0.2)

            # Plot Aditya-L1/HEL1OS/CZT
            ax1 = plt.subplot(gs[0])
            current_panel = 1
            plt.plot(helios_data['Time (UTC)'], helios_data['Count rate'], color='red', linestyle='None', marker='.',
                     markersize=6, label='80-150 keV')
            plt.axvspan(start, end, color='yellow', alpha=0.2)  # Assuming highlight_start and highlight_end were meant to be start and end
            plt.xlim(event_start, event_end)
            plt.ylim(6,)
            ax1.xaxis.set_major_locator(mdates.HourLocator(interval=p*24))
            plt.yscale('log')
            plt.yticks(fontsize=fs, fontname='serif')
            plt.ylabel('Count rate', fontsize=fs)
            plt.title('Aditya-L1/HEL1OS', fontsize=fs , fontweight=1000)
            plt.grid(True, which='both', linestyle='--', linewidth=0.5, alpha=0.5)
            ax1.tick_params(axis='x', labelbottom=False)
            plt.legend(fontsize=fs - 4, loc='upper right')

            # Plot Aditya-L1/ASPEX/STEPS/IM
            if (steps_im is not None and steps_ps is not None):
                ax2 = plt.subplot(gs[current_panel])
                plt.plot(steps_im['UTC'], steps_im['Flux'], color='blue', lw=2.5)
                plt.xlim(event_start, event_end)
                plt.yscale('log')
                ax2.xaxis.set_major_locator(mdates.HourLocator(interval=p*24))
                plt.yticks(fontsize=fs)
                plt.xticks(fontsize=0.001)
                plt.ylabel('Differential ion flux\n[(cm$^{2}$-s-sr-Mev)$^{-1}$]', fontsize=fs)
                plt.grid(True, which='both', linestyle='--', linewidth=0.5, alpha=0.5)
                #plt.legend(fontsize=fs - 4)
                plt.title('Aditya-L1/ASPEX/STEPS/IM', fontsize=fs , fontweight=1000)
                ax2.tick_params(axis='x', labelbottom=False)
                current_panel +=1

            # Plot Aditya-L1/ASPEX/STEPS/PS_Outer
                ax3 = plt.subplot(gs[current_panel])
                plt.plot(steps_ps['UTC'], steps_ps['Flux'], color='green', lw=2.5)
                plt.xlim(event_start, event_end)
                plt.yscale('log')
                ax3.xaxis.set_major_locator(mdates.HourLocator(interval=p*24))
                ax3.xaxis.set_major_formatter(mdates.DateFormatter('%d/%m \n%Y'))
                plt.xticks(fontsize=fs)
                plt.yticks(fontsize=fs)
                plt.xlabel('Time (UTC)', fontsize=fs)
                plt.ylabel('Differential ion flux\n[(cm$^{2}$-s-sr-Mev)$^{-1}$]', fontsize=fs)
                plt.grid(True, which='both', linestyle='--', linewidth=0.5, alpha=0.5)
                #plt.legend(fontsize=fs - 4)
                plt.title('Aditya-L1/ASPEX/STEPS/PS_Outer', fontsize=fs, fontweight=1000)
                current_panel +=1

            if (steps_ps is not None and steps_im is None):
                ax3 = plt.subplot(gs[current_panel])
                plt.plot(steps_ps['UTC'], steps_ps['Flux'], color='green', lw=2.5)
                plt.xlim(event_start, event_end)
                plt.yscale('log')
                ax3.xaxis.set_major_locator(mdates.HourLocator(interval=p*24))
                ax3.xaxis.set_major_formatter(mdates.DateFormatter('%d/%m \n%Y'))
                plt.xticks(fontsize=fs)
                plt.yticks(fontsize=fs)
                plt.xlabel('Time (UTC)', fontsize=fs)
                plt.ylabel('Differential ion flux\n[(cm$^{2}$-s-sr-Mev)$^{-1}$]', fontsize=fs)
                plt.grid(True, which='both', linestyle='--', linewidth=0.5, alpha=0.5)
                #plt.legend(fontsize=fs - 4)
                plt.title('Aditya-L1/ASPEX/STEPS/PS_Outer', fontsize=fs, fontweight=1000)
                current_panel +=1

            if (steps_ps is None and steps_im is not None):
                ax2 = plt.subplot(gs[current_panel])
                plt.plot(steps_im['UTC'], steps_im['Flux'], color='green', lw=2.5)
                plt.xlim(event_start, event_end)
                plt.yscale('log')
                ax2.xaxis.set_major_locator(mdates.HourLocator(interval=p*24))
                ax2.xaxis.set_major_formatter(mdates.DateFormatter('%d/%m \n%Y'))
                plt.xticks(fontsize=fs)
                plt.yticks(fontsize=fs)
                plt.xlabel('Time (UTC)', fontsize=fs)
                plt.ylabel('Differential ion flux\n[(cm$^{2}$-s-sr-Mev)$^{-1}$]', fontsize=fs)
                plt.grid(True, which='both', linestyle='--', linewidth=0.5, alpha=0.5)
                #plt.legend(fontsize=fs - 4)
                plt.title('Aditya-L1/ASPEX/STEPS/IM', fontsize=fs, fontweight=1000)
                current_panel +=1



            # Adjust layout and save/show plot
            plt.tight_layout()


            if ask_save_individual.lower() == 'yes':
                filename = f"CrossValidation_Event{start.strftime('%Y%m%dT%H%M%S')}.png"
                plt.savefig(savedir+filename,dpi=300)
                print(f"Saved plot as {filename}")
            plt.show()
    print('\n')
    print('======================================================================')
    print('CROSS VALIDATION DONE')
    return output
            
