import time
import os
os.system('cls' if os.name == 'nt' else 'clear')

import subprocess
import sys
import zipfile

sys.stdout.reconfigure(encoding='utf-8')
start_time = time.time()

import pandas as pd
import numpy as np  

import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.neural_network import MLPRegressor

mlflow.set_tracking_uri('sqlite:///mlflow.db')
mlflow.set_experiment('california_housing_rna')

#######################################################################################################

print('\n'+' Carga de dados '.center(80,'#')+'\n')

df = pd.read_csv('data/housing_preprocessed.csv', sep=',', decimal='.', encoding='utf-8')

print('--> Dados carregados com sucesso!')

#------------------------------------------------------------------------------------------------------

X = df.drop(columns=['valor_mediano_imovel'])
y = df['valor_mediano_imovel']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

#------------------------------------------------------------------------------------------------------

modelos = {
    # 'LinearRegression': {
    #     'modelo': LinearRegression(),
    #     'params': {
    #         'fit_intercept': [True, False]
    #     }
    # },
    # 'LinearRegression_Poly': {
    #     'modelo': Pipeline([
    #         ('poly', PolynomialFeatures()),
    #         ('lr',   LinearRegression())
    #     ]),
    #     'params': {
    #         'poly__degree'      : [2, 3],
    #         'lr__fit_intercept' : [True, False]
    #     }
    # },
    # 'RandomForest': {
    #     'modelo': RandomForestRegressor(random_state=42),
    #     'params': {
    #         'n_estimators'     : [100, 200],
    #         'max_depth'        : [10, 20, None],
    #         'min_samples_split': [2, 5]
    #     }
    # },
    # 'GradientBoosting': {
    #     'modelo': GradientBoostingRegressor(random_state=42),
    #     'params': {
    #         'n_estimators'  : [100, 200],
    #         'max_depth'     : [3, 5],
    #         'learning_rate' : [0.05, 0.1]
    #     }
    # },
    'MLP': {
        'modelo': MLPRegressor(random_state=42, max_iter=500),
        'params': {
            'hidden_layer_sizes' : [(300,)],
            'activation'         : ['relu'],
            'learning_rate_init' : [0.001, 0.01]
        }
    }
}

#------------------------------------------------------------------------------------------------------

print('\n'+' Treinamento dos modelos '.center(80,'#')+'\n')

for nome, config in modelos.items():
    print(f'Treinando {nome}...')

    grid = GridSearchCV(
        config['modelo'],
        config['params'],
        cv=5,
        scoring='neg_root_mean_squared_error',
        n_jobs=-1,
        verbose=1
    )

    grid.fit(X_train, y_train)
    y_pred = grid.best_estimator_.predict(X_test)

    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae  = mean_absolute_error(y_test, y_pred)
    mse  = mean_squared_error(y_test, y_pred)
    r2   = r2_score(y_test, y_pred)

    with mlflow.start_run(run_name=nome):
        mlflow.log_param('modelo', nome)
        mlflow.log_params(grid.best_params_)
        mlflow.log_metric('rmse', rmse)
        mlflow.log_metric('mae',  mae)
        mlflow.log_metric('mse',  mse)
        mlflow.log_metric('r2',   r2)
        mlflow.sklearn.log_model(grid.best_estimator_, artifact_path=nome, registered_model_name=nome)

    print(f'    Melhores params : {grid.best_params_}')
    print(f'    RMSE : {rmse:,.0f}')
    print(f'    MAE  : {mae:,.0f}')
    print(f'    MSE  : {mse:,.0f}')
    print(f'    R2   : {r2:.4f}')
    print()

print('--> Experimentos salvos em mlflow.db!')
print('--> Para visualizar rode: mlflow ui --backend-store-uri sqlite:///mlflow.db')

#######################################################################################################
 # end!
#######################################################################################################
print('\n'+' Fim do processamento! '.center(80,'#')+'\n')
end_time = time.time()
execution_time_seconds = end_time - start_time
execution_minutes = int(execution_time_seconds // 60)
execution_seconds = int(execution_time_seconds % 60)
execution_time_str = f"{execution_minutes} minutos, {execution_seconds} segundos"
print("Tempo de execução:", execution_time_str)