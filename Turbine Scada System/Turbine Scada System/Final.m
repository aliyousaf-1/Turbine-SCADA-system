clc;
clear all;
close all;

% Load the dataset
filename = 'Combined_DataSet.xlsx'; % Replace with your file name
data = readtable(filename);

% Ensure Timestamp is in datetime format
if ~isa(data.Timestamp, 'datetime')
    data.Timestamp = datetime(data.Timestamp);
end

failure_data = data(strcmp(data.Event, 'Fault') | strcmp(data.Event, 'Safety Critical fault'), :);

rng(1); % Fixed seed for reproducibility
% Initialize variables
events_to_consider = {'Fault', 'Safety Critical Fault'};
minimum_TTF = 5; % Minimum Time to Failure (in minutes)
filtered_data = []; % Store filtered data for prediction

% Loop through each turbine
for i = 1:height(data)
    % Check if the current event is "Fault" or "Safety Critical Fault"
    if ismember(data.Event{i}, events_to_consider)
        % Get the corresponding Status (ON) and Event number from 'Name'
        if strcmp(data.Status{i}, 'ON')
            event_number = data.Name{i}; % Event number
            event_timestamp = data.Timestamp(i); % Event timestamp (datetime)
            
            % Look for the corresponding OFF status event
            next_off_row = find(strcmp(data.Name, event_number) & strcmp(data.Status, 'OFF') & data.Timestamp > event_timestamp, 1);
            
            % If an OFF status is found for the event number
            if ~isempty(next_off_row)
                % Calculate the Time to Failure (TTF)
                time_to_failure = minutes(data.Timestamp(next_off_row) - event_timestamp);
                
                % Only consider events where TTF is greater than 150 minutes
                if time_to_failure > minimum_TTF
                    % Add relevant information to filtered data
                    filtered_data = [filtered_data; data(i, {'Wind_Speed_m_s', 'Power_kW'})];
                end
            end
        end
    end
end

% Prepare data for Neural Network training
X_filtered = filtered_data.Wind_Speed_m_s; % Input feature (wind speed)
Y_filtered = filtered_data.Power_kW; % Output feature (power generated)

% Scale both input and output data
X_scaled_filtered = (X_filtered - mean(X_filtered)) / std(X_filtered);  % Standardize wind speed
Y_scaled_filtered = (Y_filtered - mean(Y_filtered)) / std(Y_filtered);  % Standardize power generated

% Create a neural network with more hidden nodes and layers
net = feedforwardnet([20, 10]); % Example with two hidden layers

% Adjust training parameters
net.trainParam.epochs = 1000;      % Increase the number of epochs
net.trainParam.lr = 0.001;         % Set a smaller learning rate
net.trainParam.max_fail = 10;      % Use early stopping (stop if validation error doesn't improve for 10 iterations)

% Train the neural network on filtered data
net = train(net, X_scaled_filtered', Y_scaled_filtered');

% Predict power for all wind speed entries in the dataset
X_all = data.Wind_Speed_m_s; % All wind speed entries
X_scaled_all = (X_all - mean(X_filtered)) / std(X_filtered); % Scale using filtered data stats
Y_pred_scaled_all = net(X_scaled_all'); % Predict scaled power
Y_pred_all = Y_pred_scaled_all' * std(Y_filtered) + mean(Y_filtered); % Reverse scaling

% Save wind speed, actual power, and predicted power for the complete dataset
output_data_all = table(data.Wind_Speed_m_s, data.Power_kW, Y_pred_all, ...
                        'VariableNames', {'Wind_Speed_m_s', 'Actual_Power_kW', 'Predicted_Power_kW'});
writetable(output_data_all, 'predicted_power_complete_dataset.xlsx');
fprintf('Predicted power output with actual values saved to "predicted_power_complete_dataset.xlsx".\n');

% Read data from the saved Excel file
saved_data = readtable('predicted_power_complete_dataset.xlsx');

% Plot actual vs predicted power for the entire dataset
figure;

% Scatter plot for actual power
scatter(saved_data.Wind_Speed_m_s, saved_data.Actual_Power_kW, 'b.', 'DisplayName', 'Actual Power'); % Blue scatter for actual power
hold on;

% Scatter plot for predicted power from the Excel file
scatter(saved_data.Wind_Speed_m_s, saved_data.Predicted_Power_kW, 'r.', 'DisplayName', 'Predicted Power'); % Red scatter for predicted power

% Add labels, title, and legend
xlabel('Wind Speed (m/s)');
ylabel('Power (kW)');
title('Actual vs Predicted Power vs Wind Speed (Fetched from Excel File)');
legend('show');
grid on;
hold off;

% Initialize containers for storing results
repair_times = [];
failure_times = [];
mttf_times = [];
turbine_ids = [];

% Unique turbines
unique_turbines = unique(failure_data.Turbine_ID);

% Loop through each turbine
for t = 1:length(unique_turbines)
    turbine_id = unique_turbines{t};
    turbine_data = data(strcmp(data.Turbine_ID, turbine_id), :); % Data for the specific turbine
    turbine_faults = failure_data(strcmp(failure_data.Turbine_ID, turbine_id), :); % Faults for the turbine

    % ---- MTTR Calculation ----
    for i = 1:height(turbine_faults)
        event_name = turbine_faults.Name{i};
        failure_time = turbine_faults.Timestamp(i);

        % Get rows with the same turbine ID and event name
        same_event_rows = turbine_data(strcmp(turbine_data.Name, event_name), :);
        same_event_rows = sortrows(same_event_rows, 'Timestamp'); % Sort by timestamp

        % Find the 'OFF' timestamp
        off_idx = find(strcmp(same_event_rows.Status, 'OFF'), 1);

        if ~isempty(off_idx)
            % Find the 'ON' timestamp after the 'OFF'
            on_idx = find(strcmp(same_event_rows.Status, 'ON') & ...
                          same_event_rows.Timestamp > same_event_rows.Timestamp(off_idx), 1);

            if ~isempty(on_idx)
                % Calculate repair time
                repair_time_minutes = minutes(same_event_rows.Timestamp(on_idx) - same_event_rows.Timestamp(off_idx));
                if repair_time_minutes > 0
                    repair_times = [repair_times; repair_time_minutes];
                    turbine_ids = [turbine_ids; {turbine_id}];
                end
            end
        end
    end

    % ---- MTBF Calculation ----
    turbine_failures = sortrows(turbine_faults, 'Timestamp'); % Sort failures by timestamp
    for j = 2:height(turbine_failures)
        failure_gap = minutes(turbine_failures.Timestamp(j) - turbine_failures.Timestamp(j - 1));
        if failure_gap > 0
            failure_times = [failure_times; failure_gap];
            turbine_ids = [turbine_ids; {turbine_id}];
        end
    end

    % ---- MTTF Calculation ----
    for i = 1:height(turbine_faults)
        event_name = turbine_faults.Name{i};
        same_event_rows = turbine_data(strcmp(turbine_data.Name, event_name), :);
        same_event_rows = sortrows(same_event_rows, 'Timestamp');

        % Find the 'ON' timestamp
        on_idx = find(strcmp(same_event_rows.Status, 'ON'), 1);

        if ~isempty(on_idx)
            % Find the 'OFF' timestamp after 'ON'
            off_idx = find(strcmp(same_event_rows.Status, 'OFF') & ...
                           same_event_rows.Timestamp > same_event_rows.Timestamp(on_idx), 1);

            if ~isempty(off_idx)
                % Calculate MTTF
                mttf_minutes = minutes(same_event_rows.Timestamp(off_idx) - same_event_rows.Timestamp(on_idx));
                if mttf_minutes > 0
                    mttf_times = [mttf_times; mttf_minutes];
                    turbine_ids = [turbine_ids; {turbine_id}];
                end
            end
        end
    end
end

% ---- Grouping and Display ----
disp('--- Results ---');

% MTTR
if ~isempty(repair_times)
    mttr_hours = mean(repair_times) / 60;
    fprintf('Mean Time to Repair (MTTR): %.2f hours\n', mttr_hours);
else
    disp('No valid repair times found for MTTR.');
end

% MTBF
if ~isempty(failure_times)
    mtbf_hours = mean(failure_times) / 60;
    fprintf('Mean Time Between Failures (MTBF): %.2f hours\n', mtbf_hours);
else
    disp('No valid failure times found for MTBF.');
end

% MTTF
if ~isempty(mttf_times)
    mttf_hours = mean(mttf_times) / 60;
    fprintf('Mean Time to Failure (MTTF): %.2f hours\n', mttf_hours);
else
    disp('No valid failure times found for MTTF.');
end


disp('----------------------------------------------------------');


rng(2); % Fixed seed for reproducibility
% Extract Gen_Speed values
Gen_Speed = data{:, 'Gen_Speed'};

% Check for NaN values and remove them
if any(isnan(Gen_Speed))
    warning('Gen_Speed data contains NaN values. Removing NaNs.');
    Gen_Speed = Gen_Speed(~isnan(Gen_Speed)); % Remove NaN values
end

% Convert all values to positive and remove zeros
Gen_Speed = abs(Gen_Speed); % Convert all values to positive
Gen_Speed = Gen_Speed(Gen_Speed > 0); % Remove any zero values

% Verify that there are valid Gen_Speed values
if isempty(Gen_Speed)
    error('No valid Gen_Speed values found in the data.');
end

% ------------------------------
% 1.1 Turbine Runtime Calculation
% ------------------------------

runtime_data = readtable(filename, 'Sheet', 1); % Replace 1 with correct sheet index

% Verify required columns are present
requiredColumns = {'Turbine_ID', 'Timestamp', 'Status'};
if ~all(ismember(requiredColumns, runtime_data.Properties.VariableNames))
    error('The required columns (%s) are missing in the sheet.', strjoin(requiredColumns, ', '));
end

% Convert 'Timestamp' column to datetime
runtime_data.Timestamp = datetime(runtime_data.Timestamp, 'InputFormat', 'dd.MM.yyyy HH:mm:ss', 'Locale', 'en_US');

% Map 'Status' to numeric (1 = ON, 0 = OFF)
runtime_data.Status = strcmpi(runtime_data.Status, 'ON');

% Calculate total runtime for each turbine
try
    total_runtime = calculateTurbineRuntime(runtime_data);
    disp('Total Runtime for Each Turbine (in hours):');
    disp(total_runtime);
catch ME
    disp('An error occurred while calculating turbine runtimes:');
    disp(ME.message);
end
% ------------------------------
% 2. Fit Weibull Distribution
% ------------------------------

% Extract and clean wind speed for failures
wind_speed_failure = failure_data.Wind_Speed_m_s;
wind_speed_failure = wind_speed_failure(~isnan(wind_speed_failure));
% Weibull fit
[paramEsts, ~] = wblfit(wind_speed_failure);
scale = paramEsts(1); % Scale parameter
shape = paramEsts(2); % Shape parameter

% Display Weibull parameters
disp(['Scale parameter (η): ', num2str(scale)]);
disp(['Shape parameter (β): ', num2str(shape)]);


% ------------------------------
% 3. Monte Carlo Simulation
% ------------------------------

num_simulations = 100000;
time_period = 10;
% Simulate failure times using Weibull distribution
simulated_failure_times = wblrnd(scale, shape, num_simulations, 1);

% Calculate failure probability
failure_probability = sum(simulated_failure_times >= time_period) / num_simulations;
disp(['Failure Probability within ', num2str(time_period), ' units of time: ', num2str(failure_probability)]);

simulated_times = round(simulated_failure_times);

% ------------------------------
% 4. Markov Simulation
% ------------------------------

% Define states
states = ["Low", "Medium", "High"];
num_states = length(states);

% Transition probability matrix
transition_matrix = [
    0.9066 0.0934 0;  % From Low
    0.0798 0.8872 0.0330;  % From Medium
    0 0.0419 0.9581;  % From High
];

% Validate the transition matrix
if any(abs(sum(transition_matrix, 2) - 1) > 1e-6)
    error('Transition matrix rows must sum to 1.');
end

% Initial state
current_state = randi(num_states);
state_sequence = strings(num_simulations, 1);
state_sequence(1) = states(current_state);

% Simulate state transitions
for i = 2:num_simulations
    % Determine next state based on transition probabilities
    current_state = find(mnrnd(1, transition_matrix(current_state, :)));
    state_sequence(i) = states(current_state);
end

% Convert state_sequence to ordinal categorical
state_sequence = categorical(state_sequence, ...
    ["Low", "Medium", "High"], 'Ordinal', true);
pd = fitdist(Gen_Speed, 'Weibull');
shape2 = pd.A; % Shape parameter (beta)
scale2 = pd.B; % Scale parameter (eta)
num_simulations2 = 10000; % Adjust this value as needed
simulated_failures = wblrnd(scale2, shape2, num_simulations2, 1);
simulated_times2 = round(simulated_failures);
% ------------------------------
% 5. Visualization
% ------------------------------

% 5a. Plot Weibull PDF and Histogram
x = linspace(min(wind_speed_failure), max(wind_speed_failure), 100);
pdf_values = wblpdf(x, scale, shape);

figure;
histogram(wind_speed_failure, 'Normalization', 'pdf', 'FaceAlpha', 0.6, 'EdgeColor', 'none');
hold on;
plot(x, pdf_values, 'b-', 'LineWidth', 2);
xlabel('Wind Speed (m/s)');
ylabel('Probability Density');
title('Weibull PDF for Failure Wind Speeds');
legend('Histogram (Wind Speed)', 'Weibull PDF');
grid on;

% 5b. Plot histogram of simulated failure times
figure;
histogram(simulated_failure_times, 'Normalization', 'pdf', 'FaceAlpha', 0.6, 'EdgeColor', 'none');
hold on;
x = linspace(0, max(simulated_failure_times), 1000);
pdf_values = wblpdf(x, scale, shape);
plot(x, pdf_values, 'r-', 'LineWidth', 2);
xlabel('Time to Failure');
ylabel('Probability Density');
title('Monte Carlo Simulation with Weibull PDF');
legend('Simulated Failure Times', 'Weibull PDF');
grid on;


% 5c. Plot Markov simulation over Weibull-distributed time
time_steps = cumsum(simulated_times2); % Generate cumulative time steps

figure;
stairs(time_steps(1:100), state_sequence(1:100), 'LineWidth', 2);
xlabel('Cumulative Time');
ylabel('State');
title('Markov Simulation');
grid on;
ylim([categorical("Low", ["Low", "Medium", "High"]), ...
      categorical("High", ["Low", "Medium", "High"])]);

% ------------------------------
% Function to Calculate Turbine Runtime
% ------------------------------

function runtimeTable = calculateTurbineRuntime(data)
    % Validate input columns
    requiredColumns = {'Turbine_ID', 'Timestamp', 'Status'};
    for col = requiredColumns
        if ~ismember(col, data.Properties.VariableNames)
            error('Missing column: %s', col{1});
        end
    end

    % Extract unique turbines
    turbines = unique(data.Turbine_ID); % Unique turbine identifiers

    % Initialize output table
    runtimeTable = table(turbines, zeros(length(turbines), 1), ...
        'VariableNames', {'Turbine_ID', 'TotalRuntime'});

    % Calculate runtime for each turbine
    for i = 1:length(turbines)
        % Filter data for the current turbine
        turbineData = data(strcmp(data.Turbine_ID, turbines{i}), :);

        % Ensure timestamps are sorted
        turbineData = sortrows(turbineData, 'Timestamp');

        % Filter active periods
        activePeriods = turbineData.Status == 1;

        % Check for sufficient active periods
        if sum(activePeriods) < 2
            warning('Insufficient active periods for turbine %s.', turbines{i});
            continue;
        end

        % Compute time differences between consecutive active timestamps
        activeTimes = turbineData.Timestamp(activePeriods);
        timeDiffs = diff(activeTimes);

        % Sum the active time differences
        totalRuntime = sum(timeDiffs);

        % Store runtime in hours
        runtimeTable.TotalRuntime(i) = hours(totalRuntime);
    end
end


