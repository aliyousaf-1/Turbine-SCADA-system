% Load the dataset
data = readtable('Combined_DataSet.xlsx', 'Sheet', 'Complete Data');

% Extract input features and actual output
wind_speed = data.Wind_Speed_m_s; 
gen_speed = data.Gen_Speed;      
power_actual = data.Power_kW;     
% Prepare the input table for the model
inputTable = table(wind_speed, gen_speed, 'VariableNames', {'Wind_Speed_m_s', 'Gen_Speed'});

% Use the trained model to predict
power_predicted = trainedModel.predictFcn(inputTable);

% Calculate performance metrics
MAE = mean(abs(power_actual - power_predicted)); % Mean Absolute Error
RMSE = sqrt(mean((power_actual - power_predicted).^2)); % Root Mean Squared Error
SS_res = sum((power_actual - power_predicted).^2); % Residual sum of squares
SS_tot = sum((power_actual - mean(power_actual)).^2); % Total sum of squares
R2 = 1 - (SS_res / SS_tot); % R-squared

% Display the performance metrics
fprintf('Performance Metrics:\n');
fprintf('Mean Absolute Error (MAE): %.2f kW\n', MAE);
fprintf('Root Mean Squared Error (RMSE): %.2f kW\n', RMSE);
fprintf('R-squared (R²): %.4f\n', R2);

% Plot the results
figure;
hold on;
scatter3(wind_speed, gen_speed, power_actual, 'b', 'DisplayName', 'Actual Power');
scatter3(wind_speed, gen_speed, power_predicted, 'r', 'DisplayName', 'Predicted Power');
xlabel('Wind Speed (m/s)');
ylabel('Gen Speed');
zlabel('Power (kW)');
legend;
title('Actual vs Predicted Power');
grid on;
hold off;
