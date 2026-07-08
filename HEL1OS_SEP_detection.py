#====================================================================================================
#                              HEL1OS SEP contamination 
#
# Package For HEL1OS SEP Identifcation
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
HEL1OS SEP Contamination Detection Pipeline

This script identifies long-duration SEP-induced contamination
periods in HEL1OS hard X-ray light curves.

Major processing steps:
1. Generate light curves.
2. Remove non-physical data.
3. Construct a uniform cadence time series.
4. Exclude GOES flare intervals.
5. Identify and interpolate data gaps.
6. Smooth the light curve using a Savitzky-Golay filter.
7. Estimate background levels.
8. Identify candidate enhancements.
9. Merge timestamps into events.
10. Estimate quiet-period background.
11. Detect SEP events using a refined threshold.
12. Remove events dominated by interpolation.
13. Generate the final SEP contamination catalogue.
"""


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import os
import warnings
warnings.filterwarnings("ignore")
from datetime import datetime,timedelta
import math
from scipy import stats
from sklearn.linear_model import LinearRegression
import statistics
from scipy.signal import savgol_filter

def step_progress(step, total, message):
    print(
        f"\n[{step}/{total}] {message}"
    )

def sep_contamination(det,binsize,energy_range,data,flare_path,savedir):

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

    data["Time (UTC)"] = pd.to_datetime(data["Time (UTC)"])
    

    # If flare list is directly available as csv file in the disk
    flare_list=pd.read_csv(flare_path+"GF_combined.csv")
    event_starttime = pd.to_datetime(flare_list["event_starttime"])
    event_peaktime = pd.to_datetime(flare_list["event_peaktime"])
    event_endtime = pd.to_datetime(flare_list["event_endtime"])



    # # ------------------------------------------Step 1: Removing the non-physical data (count rate well below the background)---------------------------------------# #

    step_progress(1,16,"Removing non-physical data")
    # Time period of non-physical data
    rm_start = datetime(2025,9,20,0,0,0)
    rm_end = datetime(2025,10,16,0,0,0)

    # Remove non-physical data
    data = data[~((data["Time (UTC)"] >= rm_start) & (data["Time (UTC)"] <= rm_end))]

    ## Data cleaning to remove negative and infinite values
    data = data[(data["Count rate"] >= 0) & np.isfinite(data["Count rate"])]

    # # ------------------------------------------Step 2: Generate dataset with continuous cadence---------------------------------------# #

    step_progress(2,16,"Generating continuous cadence")
    # Expected cadence is 1 min
    expected_cadenace = pd.Timedelta(binsize)

    # Rebin the dataframe such that timestamps exists equivalent to the cadence within the range
    data = data.set_index("Time (UTC)")
    full_idx = pd.date_range(data.index.min(),data.index.max(),freq=expected_cadenace)

    # Dataframe without cadence gap and filled with Nan (where there is no data)
    df_nogap = data.reindex(full_idx)
    df_nogap.reset_index(inplace=True)
    df_nogap.rename(columns={"index":"Time (UTC)"},inplace=True)


    # # ------------------------------------------Step 3: Exclude the flare durations from the light curve---------------------------------------# #


    # Function to remove flare durations
    step_progress(3,16,"Removing flare intervals")
    def flare_remove(df_flare_remove):
        """
        Remove time intervals associated with GOES soft X-ray flares.

        Each flare interval is removed from the HEL1OS light curve using
        the flare start and end times obtained from the GOES flare catalogue.
        An additional one-minute buffer prior to the flare start time is
        included to account for possible hard X-ray emission preceding the
        soft X-ray onset.

        Parameters
        ----------
        df_flare_remove : pandas.DataFrame
            Light-curve dataframe containing at least a time column
            ('Time (UTC)') and count-rate information. The flare intervals are
            excluded from this dataframe.

        Returns
        -------
        pandas.DataFrame
            Dataframe with flare-contaminated intervals removed and
            reindexed onto the original cadence grid.
        """

        df_flare_remove.reset_index(inplace=True)
        
        # To account for hard X-rays (time range: one min before the start of soft X-rays)
        l = timedelta(minutes=1)
        # Remove flare timestamps
        for _,row in flare_list.iterrows():
            df_flare_remove = df_flare_remove[~((df_flare_remove["Time (UTC)"] >= (pd.to_datetime(row["event_starttime"])-l)) & (df_flare_remove["Time (UTC)"] <= (pd.to_datetime(row["event_endtime"]))))]

       
        # Reset the dataframe
        df_flare_remove = df_flare_remove.set_index("Time (UTC)")
        df_updated = df_flare_remove.reindex(full_idx)
        if "index" in df_updated.columns:
            df_updated = df_updated.drop(columns=["index"])
        df_updated.reset_index(inplace=True)
        
        # Updated dataFrame after removing flare timestamps
        df_updated.rename(columns={"index":"Time (UTC)"},inplace=True)
        df_q = df_updated.copy()
        
        return df_updated


    # This is the dataframe without flare time intervals
    df_new = flare_remove(df_nogap)


    # # ------------------------------------------Step 4: Identify missing gaps (actal gap+flare time)---------------------------------------# #



    # Function to identify the start and stop of gaps
    step_progress(4,16,"Identifying data gaps")
    def identify_missing_gaps(df, time_col, counts_col):
        """
        Identify intervals with missing count-rate values.

        Missing data are identified using NaN values in the count-rate
        column. Consecutive NaN samples are grouped into individual gaps,
        and the start and end timestamps of each gap are returned.

        Parameters
        ----------
        df : pandas.DataFrame
            Input light curve.

        time_col : str
            Name of the timestamp column.

        counts_col : str
            Name of the count-rate column.

        Returns
        -------
        pandas.DataFrame
            Dataframe containing:

            - Gap Start
            - Gap End

        for every detected gap.
        """
        
        # Detect where counts are NaN
        df["is_missing"] = df[counts_col].isna()

        # Identify the start of each gap (transition from non-NaN to NaN)
        df["gap_start"] = (df["is_missing"] & ~df["is_missing"].shift(1, fill_value=False))

        # Identify the end of each gap (transition from NaN to non-NaN)
        df["gap_end"] = (df["is_missing"] & ~df["is_missing"].shift(-1, fill_value=False))

        # Extract the start and end times of each gap
        gap_starts = df.loc[df["gap_start"], time_col].reset_index(drop=True)
        gap_ends = df.loc[df["gap_end"], time_col].reset_index(drop=True)
     
        # Combine start and end times into a single DataFrame
        gaps_df = pd.DataFrame({
            "Gap Start": gap_starts,
            "Gap End": gap_ends
        })
        
        cc = ["is_missing","gap_start","gap_end"]
        df = df.drop(columns=cc,inplace=True)

        return gaps_df



    # Identify gaps in the counts column
    gaps1 = identify_missing_gaps(df_new, time_col="Time (UTC)", counts_col="Count rate")


    # # ------------------------------------------Step 5: Interpolation of the gaps using Linear Regression---------------------------------------# #

    step_progress(5,16,"Interpolation of data gaps")
    # Function for interpolation
    def interpolation_gap(df_gaps, df_to_interpolate):
        """
        Fill missing data gaps using local linear-regression interpolation.

        For each detected gap, up to five valid samples immediately before
        and after the gap are used to construct a linear regression model.
        The fitted model is then used to estimate count-rate values within
        the missing interval.

        This approach preserves long-term trends while avoiding abrupt
        discontinuities at gap boundaries.

        Parameters
        ----------
        df_gaps : pandas.DataFrame
            Dataframe containing gap start and end times of each gaps detected.

        df_to_interpolate : pandas.DataFrame
            Light curve containing NaN values within identified gaps to interpolate.

        Returns
        -------
        pandas.DataFrame
            Light curve with interpolated count-rate values replacing
            missing samples.
        """
        
        
        # Iterate over all the gaps in the dataframe
        for i in range(len(df_gaps)):
            

            # Get the starting and ending index of the gap
            start_ind = df_to_interpolate[df_to_interpolate["Time (UTC)"] == df_gaps["Gap Start"][i]].index[0]
            end_ind = df_to_interpolate[df_to_interpolate["Time (UTC)"] == df_gaps["Gap End"][i]].index[0]
            
            # Define the maximum number of points to look at (max 5 before and after the gap)
            len_param = 5

            # Get the data points available before the gap (up to 5 points)
            # Ensure to not go out of bounds (if less than 5 points are available)
            start_ind = max(0, start_ind - len_param)  # Minimum index should be 0
            end_ind = min(len(df_to_interpolate) - 1, end_ind + len_param)  # Maximum index should be the last row
            
            # Get the data around the gap (before and after)
            df_test = df_to_interpolate.iloc[start_ind:end_ind+1]

            # Create a "numeric" version of the time for regression (convert datetime to number)
            df_test["Time Numeric"] = df_test["Time (UTC)"].astype("int64") // (10**9)
            
            # Identify which values are available (not NaN) and which are missing (NaN)
            mask = df_test["Count rate"].notna()  # True for available values
            miss_mask = df_test["Count rate"].isna()  # True for missing values

            # If there is no known data (no non-NaN values), skip this gap
            if mask.sum() == 0:
                continue

            # Get the known data for linear regression (non-NaN values)
            X_known = df_test.loc[mask, "Time Numeric"].values.reshape(-1, 1)
            Y_known = df_test.loc[mask, "Count rate"].values

            # Fit a linear regression model to the known data
            model = LinearRegression()
            model.fit(X_known, Y_known)

            # Predict the values for all points in the range (including the gap)
            X_all = df_test["Time Numeric"].values.reshape(-1, 1)
            Y_all = model.predict(X_all)
            
            missing_indices = df_test[miss_mask].index
            
            if len(missing_indices) == 0:
                continue

            if len(missing_indices)!= len(Y_all[miss_mask]):
                continue
       
            # Replace the missing values in the original DataFrame with predicted values
            df_to_interpolate.loc[missing_indices, "Count rate"] = Y_all[miss_mask]


        return df_to_interpolate


    # Interpolation using 5 data points before and after the gap
    interp = interpolation_gap(gaps1,df_new)


    # # ------------------------------------------Step 6: Savitzky-Golay filter---------------------------------------# #


    # The method operates by fitting a low-order polynomial to data points within a sliding window using a least-squares approach, with the smoothed value evaluated at the central point of the window. This procedure is applied iteratively across the entire time series to produce a smoothed signal.


    step_progress(6,16,"Applying Savitzky-Golay filter")
    
    
    def SV_filter(df_to_filter):
        """
        Smooth the interpolated light curve using a Savitzky-Golay filter.

        A third-order polynomial is fitted within a moving window of
        420 samples to suppress short-term fluctuations while preserving
        long-duration variations relevant to SEP contamination studies.

        The mode of the filtered count-rate distribution is used as an
        initial estimate of the background level.

        Parameters
        ----------
        df_to_filter : pandas.DataFrame
            Interpolated light curve.

        Returns
        -------
        float
            Initial background estimate.

        pandas.DataFrame
            Dataframe containing filtered count rates.
        """

        # Main parameters of savgol function: window length and polynomial order
        window_length = 421
        polyorder =3
        
        
        # Filter the data using savgol filter
        filtered_out = savgol_filter(df_to_filter["Count rate"], window_length, polyorder)
        
        # Filtered dataframe
        df_filtered = pd.DataFrame({"Time (UTC)": df_to_filter["Time (UTC)"],"Filtered": filtered_out})
        
        # Inital guess for background
        initial_threshold=statistics.mode(np.round(filtered_out,2))
        return initial_threshold,df_filtered


    # Use savgol filter
    initial_bkg,smoothed_df  = SV_filter(interp)
    print('Mode of smoothed data:', initial_bkg)



    # # ------------------------------------------Step 7: Identify the trigger time stamps using initial guess for background---------------------------------------# #



    # Function to identify the trigger timestamps going above the background
    step_progress(7,16,"Identifying trigger time stamps")
    
    def trigger_identify(rate_threshold,rate_df):
        """
        Identify sustained count-rate enhancements above the initial
        background estimate.

        A rolling window of 150 minutes is scanned through the filtered
        light curve. A timestamp is marked as a trigger if all samples
        within the window remain above the specified threshold.

        Parameters
        ----------
        rate_threshold : float
            Initial background threshold.

        rate_df : pandas.DataFrame
            Smoothed light curve.

        Returns
        -------
        list of datetime
            Trigger timestamps corresponding to candidate long-duration
            enhancements.
        """
        rate_df.set_index("Time (UTC)",inplace=True)    
        
        # Array to save the trigger timestamps
        trigger_times = []
        
        # Rolling window with size of 150 minutes to scan the dataframe in 1 min interval 
        # Note: The cadence still remain the same
        window_size = timedelta(minutes=150)
        step_size = timedelta(minutes=1)
        
        # Start range of the window is start of dataframe and end range is a window size less than the end time
        current_time = rate_df.index[0]
        end_time = rate_df.index[-1]-window_size
        
        
        while current_time <= end_time:
            window_end = current_time + window_size
            window_data = rate_df.loc[current_time:window_end]
            
            # Midpoint of interval
            mid_time = current_time + window_size/2
            # All time stamps within the 150 minutes duration has to be greater than the threshold
            condition2 = window_data["Filtered"].min() > rate_threshold
            
            # Only then consider the mid time of that window as trigger time
            if condition2:
                trigger_times.append(mid_time)
            
            # Increment the window by step size
            current_time += step_size
            
        rate_df.reset_index(inplace=True)

        # Dataframe with trigger timestamps
        triggers = pd.DataFrame(trigger_times,columns=["Trigger times"])
      
        return trigger_times


    # Trigger timestamps obtained from SG filtered data using inital estimate for background 
    trigger_stamps=trigger_identify(initial_bkg,smoothed_df)

    # Convert it to dataframe
    aa = pd.DataFrame({"Trigger time": trigger_stamps})

    # Continue the steps only if there are trigger timestamps identified in the selected duration
    if len(trigger_stamps)==0:
        print("No candidate trigger timestamps found in the chosen period to merge to trigger events.")
    else:
        # # ------------------------------------------Step 8: Merge the trigger times with gap greater than cadence and apply gap and duration thresholds to filter the events---------------------------------------# #
        # 
        step_progress(8,16,"Merging trigger timestamps")
        def trigger_merger(peaking_times):
            """
            Merge trigger timestamps into candidate SEP events.

            The procedure consists of three stages:

            1. Consecutive trigger timestamps separated by less than the
               cadence threshold are grouped into a single event.

            2. Nearby events separated by less than the gap threshold are
               merged together.

            3. Events shorter than the minimum duration threshold are removed.

            Parameters
            ----------
            peaking_times : list
                Trigger timestamps identified from the trigger identify stage.

            Returns
            -------
            pandas.DataFrame
                Candidate event catalogue containing start and end times.
            """
            
            # Section 1: First sorting and grouping events using candence threshold
            cadence_threshold = timedelta(minutes=1) # cadence of the data
            
            event_start_stop = []

            if peaking_times:
                start_time = peaking_times[0]
                prev_time = peaking_times[0]
                
                # If the trigger time stamps of consecutive events are separated by more than 1 min (cadence), then consider 
                # the initial timestamp as the end of previous event and the next one as start of new event
                for t in peaking_times[1:]:
                    if t - prev_time > cadence_threshold:
                        event_start_stop.append({"Start": start_time, "End": prev_time})
                        start_time = t
                    prev_time = t

                event_start_stop.append({"Start": start_time, "End": prev_time})
            
            # Dataframe of trigger events sorted using cadence
            trigger_events_df = pd.DataFrame(event_start_stop)
            #===========================================================================#
            
            # Section 2: Filtering the grouped events to fine tune using gap and duration threshold
                                             
            # Duration threshold of each event is minumum 5 hours, should not be flares                                 
            min_duration = timedelta(minutes=300)
            # The gap between two consecutive events should be greater than 12.5 hours                               
            gap_threshold = timedelta(minutes=570)
            
            # Start and end of current trigger events                                 
            current_start = trigger_events_df.loc[0, "Start"]
            current_end   = trigger_events_df.loc[0, "End"]

            merged_old = []

            for i in range(1, len(trigger_events_df)):
                # Start and end of next trigger events                             
                next_start = trigger_events_df.loc[i, "Start"]
                next_end   = trigger_events_df.loc[i, "End"]
                
                                             
                if next_start - current_end <= gap_threshold:
                    # if gap between new events is less than the gap threshold then merge into current event
                    current_end = max(current_end, next_end)

                else:
                    # push finished merged group
                    merged_old.append({"Start": current_start, "End": current_end})
                    current_start, current_end = next_start, next_end

            # push final merged group
            merged_old.append({"Start": current_start, "End": current_end})

            merged_df = pd.DataFrame(merged_old)
         

            # FILTER based on duration threshold
            merged = []
            
            for i in range(len(merged_df)):
                c_start = merged_df.loc[i, "Start"]
                c_end   = merged_df.loc[i, "End"]
                # if duration of an event is less than the duration threshold then discard the event 
                # otherwise consider it
                if c_end - c_start >= min_duration:
                    merged.append({"Start": c_start, "End": c_end})

            merged_df2 = pd.DataFrame(merged)

            return merged_df2

        # Trigger events
        trigger_events=trigger_merger(trigger_stamps)

        # # ------------------------------------------Step 9: Quiet period and Define new threhold---------------------------------------# #

        step_progress(9,16,"Estimating quiet period")
        
        # Function to define new threshold based on quiet period estimation
        def thresholding(df_remove_trigger,dff):
            """
            Estimate the quiet-period background and derive the particle
            detection threshold.

            Previously identified trigger events are removed from the
            smoothed light curve to construct a quiet-period dataset.
            The mean and standard deviation of this quiet period are then
            used to calculate the threshold for SEP detection.

            Parameters
            ----------
            df_remove_trigger : pandas.DataFrame
                Smoothed light curve.

            dff : pandas.DataFrame
                Candidate trigger events.

            Returns
            -------
            float
                Updated particle-detection threshold.

            pandas.DataFrame
                Quiet-period light curve.
            """

            # Copy of the smoothed light curve data    
            filtered_rate = df_remove_trigger.copy()
            
            # Discard the trigger event durations
            for _,row in dff.iterrows():
               
                filtered_rate = filtered_rate[~((filtered_rate["Time (UTC)"] >= row["Start"]) & (filtered_rate["Time (UTC)"] <= row["End"]))]
            # Quiet period light curve data
            qp = filtered_rate
            
            # Long term mean and standard deviation estimated by analyzing long term data
            # Gives a better estimate of quiet period mean and deviation
            longterm_mean = 9.33
            longterm_std = 0.78
            
            # Long term quiet period estimate
            longterm_qp = longterm_mean + (3*longterm_std) 
            
            # If the standard deviation of quiet period obtained from calculation is large,
            # then use long term quiet period for threshold estimation
            print('\n')
            if ((np.round(filtered_rate["Filtered"].std(),2)) >= 1.25*longterm_std):
                th_estimate = (longterm_qp - filtered_rate["Filtered"].mean())/filtered_rate["Filtered"].std()
                th_estimate = np.round(th_estimate,2)
                print(f"Detection threshold based on quiet-period is estimated as: Threshold = Mean of quiet-period + n * Standard deviation of quiet-period. \nStandard deviation of quiet period background is observed to be higher than long term standard deviation. Suggest to give a 'n' value of {th_estimate} for resonable estimation")
                nb = input("Enter the n value: ")

            else:
                print("Detection threshold based on quiet-period is estimated as: Mean of quiet-period + n * Standard deviation of quiet-period") 
                nb = input("Enter the n value (Press enter to take the default value of 3): ")
            
            if nb == "":
                nb = 3   
            nb = float(nb)
            
            # Particle threshold
            new_rate_ref = filtered_rate["Filtered"].mean() + (nb * filtered_rate["Filtered"].std())
        
            return new_rate_ref,qp

        # New threshold and quiet period
        particle_threshold,quiet_period = thresholding(smoothed_df,trigger_events)


        # # ------------------------------------------Step 10: Identify the possible particle enhancement timestamps---------------------------------------# #


        step_progress(10,16,"Identifying particle enhancement timestamps")
        
        def updated_trigger(new_rate_threshold,d_frame):
            
            """
            Identify candidate particle-enhancement timestamps using the
            quiet-period threshold.

            The same rolling-window methodology used for trigger identification
            is applied, but with the refined threshold derived from the
            quiet-period background estimate.

            Parameters
            ----------
            d_frame : pandas.DataFrame
                Smoothed light curve.

            new_rate_threshold : float
                Threshold derived from quiet-period statistics.

            Returns
            -------
            list of datetime
                Candidate particle-enhancement timestamps.
            """
            
            d_frame.set_index("Time (UTC)",inplace=True)
            
            # Array to save the trigger timestamps
            new_trigger_times = []
            
            
            # Rolling window with size of 150 minutes to scan the dataframe in 1 min interval 
            # Note: The cadence still remain the same
            window_size = timedelta(minutes=150)
            step_size = timedelta(minutes=1)
            
            
            # Start range of the window is start of dataframe and end range is a window size less than the end time
            current_time = d_frame.index[0]
            end_time = d_frame.index[-1]- window_size
            
            while current_time <= end_time:
                window_end = current_time + window_size
                window_data = d_frame.loc[current_time:window_end]
                
                # Midpoint of interval
                mid_time = current_time + window_size/2
                # All time stamps within the 150 minutes duration has to be greater than the threshold
                condition2 = window_data["Filtered"].min() > new_rate_threshold
                
                        
                # Only then consider the mid time of that window as trigger time
                if condition2:
                    new_trigger_times.append(mid_time)
                
                # Increment the window by step size
                current_time += step_size
                
            d_frame.reset_index(inplace=True)

            #Dataframe with particle timestamps
            new_triggers = pd.DataFrame(new_trigger_times,columns=["Trigger times"])
          
            return new_trigger_times


        # Particle time stamps identified uisng rolling window and particle threshold from quiet period background
        particle_timestamps=updated_trigger(particle_threshold,smoothed_df)

        # Dataframe of particle related enhancement timestamps
        bb = pd.DataFrame({"Trigger time": particle_timestamps})



        # # ------------------------------------------Step 11: Merge particle time stamps using cadence, gap and duration thresholds---------------------------------------# #


        step_progress(11,16,"Grouping particle enhancement timestamps to possible particle events")       
        # Identify particle events using "trigger_merger" function
        particle_events=trigger_merger(particle_timestamps)

        # # ------------------------------------------Step 12: Interpolation Criteria---------------------------------------# #

        step_progress(12,16,"Applying interpolation criteria")
        if len(particle_events)==0:
            print("No SEP induced events detected in this duration")
        else:	

            def interp_remove(df_interp_criteria,df_actual_gap):
                """
                Quantify the fraction of an event duration that is based on
                interpolated data.

                The overlap between a candidate SEP event and previously
                identified data gaps is calculated. Events dominated by
                interpolated values can subsequently be removed from the
                catalogue.

                Parameters
                ----------
                df_interp_criteria : pandas.Series
                    Row corresponding to a candidate SEP event.

                df_actual_gap : pandas.DataFrame
                    Dataframe containing identified data gaps.

                Returns
                -------
                float
                    Fraction of the event duration affected by interpolation.
                """
                            
                # The start and end of particle events identified
                trigger_start = pd.to_datetime(df_interp_criteria["Start"])
                trigger_end = pd.to_datetime(df_interp_criteria["End"])
                # Total duration of each event
                total_duration = (trigger_end - trigger_start)
                # In seconds
                duration_sec = total_duration/pd.Timedelta(seconds=1)
                
                # If the duration is less than 0, then return nothing
                if duration_sec <=0:
                    return False
                
                # Inital value
                overlap_duration = 0.0
                
                # Loop in gap periods
                for _,gap in df_actual_gap.iterrows():
                    # Gap start and end 
                    gap_start = pd.to_datetime(gap["Gap Start"])
                    gap_end = pd.to_datetime(gap["Gap End"])
                    
                    # Overlap with partilce events
                    overlap_start = max( trigger_start,gap_start)
                    overlap_end = min(trigger_end, gap_end)
                    
                    if overlap_start < overlap_end:  # There is an overlap
                        overlap_td = overlap_end - overlap_start
                        # Duration of overlap in seconds (should be less than interpolation threshold)
                        overlap_duration += overlap_td//pd.Timedelta(seconds=1)
                
                # Check if the overlap is a major portion of the event"s duration
                overlap_percentage = overlap_duration / duration_sec 
                return overlap_percentage 



            # Apply the function to filter out events
            particle_events["overlap_fraction"] = particle_events.apply(lambda df_rm: interp_remove(df_rm, gaps1),axis=1)
            # Discard event is interpolation fraction > 40%
            particle_events["remove_event"] = particle_events["overlap_fraction"] > 0.40
            # Remove the events where "remove_event" is True
            particle_events_cleaned = particle_events[~particle_events["remove_event"]].drop(columns=["remove_event"])


            particle_events_cleaned.reset_index(inplace=True)
            particle_events_cleaned.drop(columns=["index"])

            # # ------------------------------------------Step 13: Discard events showing random fluctations above and below bacground---------------------------------------# #
            step_progress(13,16,"Discarding cases showing random fluctations if any")
            valid_start=[]
            valid_end=[]

            # Loop in the particle events dataframe
            for i in np.arange(len(particle_events_cleaned)):
                # Start and end of particle events
                ss=pd.to_datetime(particle_events_cleaned["Start"][i])
                st=pd.to_datetime(particle_events_cleaned["End"][i])
                # Dataframe with gaps denoted by NaN before flare removal and outlier removal (actual data gap)
                df_nogap["Time (UTC)"]=pd.to_datetime(df_nogap["Time (UTC)"])
                # Consider only thosed periods in the dataframe with gaps that falls within the particle event interval
                dummy = df_nogap[(df_nogap["Time (UTC)"]>ss) & (df_nogap["Time (UTC)"]<st)]
                # Get fraction of points in the duration of each event that goes below the particle background
                below_fract = (dummy["Count rate"]< particle_threshold).mean()
                # Avoid such events if the fraction if greater than 0.5
                if below_fract < 0.5:
                    if ss>datetime(2025,6,29,0,0,0) and st<datetime(2025,7,12,0,0,0):
                        continue
                    else:    
                        valid_start.append(ss)
                        valid_end.append(st)



            # # ------------------------------------------Step 14: Find the duration of each event---------------------------------------# #
            step_progress(14,16,"Finding the duration of each identified event")
            # Calculate the duration of each SEP events
            event_start = valid_start
            event_end = valid_end
            duration=[]
            for i in np.arange(len(valid_start)):
                duration.append(((event_end[i]-event_start[i]).total_seconds())/(60*60*24))   


            # # ------------------------------------------Step 15: SEP contamination catalog---------------------------------------# #

            step_progress(15,16,"Generating SEP contamination catalog")
            # Dataframe of SEP induced events        
            sep_events = pd.DataFrame({"Start (UTC)":valid_start,"End (UTC)":valid_end, "Duration (days)":np.round(duration,2)})   
            # Save the dataframe
            sep_events.to_csv(savedir+"SEP_catalog.csv")


            # Print the output of algorithm

            print("-----------------------------------------------------------------------------------------")
            print("\n")
            print(f"SEP event contamination catalog")
            print("\n")
            print(sep_events)
            print("\n")
            print("-----------------------------------------------------------------------------------------")

    data.reset_index("Time (UTC)",inplace=True)

    # # ------------------------------------------Step 16: Plot the events identified---------------------------------------# #
    step_progress(16,16,"Plotting identifying SEP events")
    print('\n')
    # Plot the HEL1OS SEP contamined event durations and save the plot as png file
    ask_for_plot = input('Do you want to plot HEL1OS light curve data highlighting the SEP contaminated events? (yes/no): ')
    ask_for_save = input('Do you want to save the plot? (yes/no): ')
    if ask_for_plot.lower() == "yes":
        duration_days = (data['Time (UTC)'].max() -data['Time (UTC)'].min()).total_seconds() /86400
        n_ticks = 10 # desired number of x ticks
        p = max(1, round(duration_days / n_ticks))
        

        fs=24
        plt.figure(figsize=(20, 10))
        plt.rcParams.update({"font.family": "serif"})
        plt.plot(data["Time (UTC)"],data["Count rate"],lw=3,color="red",linestyle="None", marker=".")
        mm = quiet_period["Filtered"].mean()
        plt.axhline(y=mm, color = "purple",linestyle="--",label="Quiet period Mean",lw=3)      
        for idx,row in sep_events.iterrows():
            plt.axvspan(row["Start (UTC)"],row["End (UTC)"],color="orange",alpha=0.3)
              
        ax=plt.gca()
        ax.xaxis.set_major_locator(mdates.HourLocator(interval=p*24))
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%d/%m \n%Y'))
        plt.xlim(data["Time (UTC)"].min(),data["Time (UTC)"].max())
        plt.xticks(fontsize=fs)
        plt.yticks(fontsize=fs)
        if det == "czt":
            plt.ylim(5,)
        plt.yscale("log")
        plt.xlabel("Time (UTC)", fontsize=fs)
        plt.ylabel("Count rate",fontsize=fs)
        plt.grid(True,which="both",linestyle="--",linewidth=0.5,alpha=0.5)
        plt.legend(fontsize=fs-4)   
        plt.tight_layout()

    if ask_for_save.lower() == "yes":
        filename = f"HEL1OS_SEPevents.png"
        plt.savefig(savedir+filename,dpi=300)
        print(f"Saved plot as {filename}")
        
        plt.show()
    # # ------------------------------------------Algorithm done: SEP conatmined periods in HEL1OS data identified---------------------------------------# #
    print('\n')
    print('======================================================================')
    print('ALGORITHM DONE')
    
    return sep_events


