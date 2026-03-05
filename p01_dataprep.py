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
import matplotlib.pyplot as plt
import mlflow as mlflow

#######################################################################################################
#extração do arquivo compactado

print('\n'+' Carga de dados '.center(80,'#')+'\n')

with zipfile.ZipFile('original/archive.zip', 'r') as z:
    if os.listdir('data'):    
        print('--> Arquivos já extraídos!')
    else:
        z.extractall('data')

#------------------------------------------------------------------------------------------------------

df = pd.read_csv('data/housing.csv', sep=',', decimal='.', encoding='utf-8')

p='    '
print('--> Dados carregados com sucesso!')
print(f'{p}* Número de linhas: {df.shape[0]}')
print(f'{p}* Número de colunas: {df.shape[1]}')

#######################################################################################################
#data cleaning

print('\n'+' Data cleaning '.center(80,'#')+'\n')

df['comodos_por_domicilio']    = df['total_rooms'] / df['households']
df['quartos_por_domicilio']      = df['total_bedrooms'] / df['total_rooms']
df['pessoas_por_domicilio'] = df['population'] / df['households']

print('--> Criação de features derivadas concluída!')
#------------------------------------------------------------------------------------------------------

df = df.rename(columns={
    'longitude'          : 'longitude',
    'latitude'           : 'latitude',
    'housing_median_age' : 'idade_mediana_imovel',
    'total_rooms'        : 'total_comodos_bloco',
    'total_bedrooms'     : 'total_quartos_bloco',
    'population'         : 'populacao_bloco',
    'households'         : 'total_domicilios',
    'median_income'      : 'renda_mediana_do_bloco_ano',
    'median_house_value' : 'valor_mediano_imovel',
    'ocean_proximity'    : 'proximidade_oceano'
})

colunas = [
    'longitude',
    'latitude',
    'idade_mediana_imovel',
    'renda_mediana_do_bloco_ano',
    'proximidade_oceano',
    'total_domicilios',
    # features derivadas
    'comodos_por_domicilio',
    'quartos_por_domicilio',
    'pessoas_por_domicilio',
    'valor_mediano_imovel'
    ]

df = df[colunas]

df = pd.get_dummies(df, columns=['proximidade_oceano'], prefix='oceano', dtype=int)

traducao = {
    'oceano_NEAR BAY'   : 'oceano_perto_baia',
    'oceano_INLAND'     : 'oceano_interior',
    'oceano_NEAR OCEAN' : 'oceano_perto_oceano',
    'oceano_<1H OCEAN'  : 'oceano_menos_1h_oceano',
    'oceano_ISLAND'     : 'oceano_ilha'
}

df = df.rename(columns=traducao)

print('--> Transformação para OHE concluída!')
#------------------------------------------------------------------------------------------------------
#print(df.head())

# Contar nulos por coluna
nulos = df.isnull().sum()
nulos = nulos[nulos > 0]  

print('--> Remoção de nulos concluída!')
print(f'{p}* Total de linhas com nulo: {df.isnull().any(axis=1).sum()}')

df = df.dropna()
print(f'{p}* Linhas após remoção: {df.shape[0]}')

#------------------------------------------------------------------------------------------------------
#print(df.info())
#print(df.describe())
#print(df.head())

colunas = [
    'longitude',
    'latitude',
    'idade_mediana_imovel',
    'renda_mediana_do_bloco_ano',
    'total_domicilios',
    'comodos_por_domicilio',
    'quartos_por_domicilio',
    'pessoas_por_domicilio',
    'oceano_menos_1h_oceano',
    'oceano_interior',
    'oceano_ilha',
    'oceano_perto_baia',
    'oceano_perto_oceano',
    'valor_mediano_imovel'  # target por último
]

df = df[colunas]

df.to_csv('data/housing_preprocessed.csv', index=False, encoding='utf-8')

print('--> Exportação do conjunto de dados concluída!')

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
