# Radar ENEM

Aplicacao web em Streamlit que compara as notas informadas pelo usuario com microdados publicos do ENEM. O dashboard apresenta percentil, media e comparativos por renda, escola e UF.

## Executar localmente

Requer Python 3.11 ou superior. Para usar a base completa, coloque o arquivo oficial `MICRODADOS_ENEM_2023.csv` em `CSV/`.

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
py -m pip install -r requirements.txt
py -m streamlit run app.py
```

O app utiliza somente arquivos de participantes que contenham notas do ENEM. Arquivos de itens e competencias de redacao nao sao combinados artificialmente com participantes.

## Dados para hospedagem

O repositorio inclui `CSV/RADAR_ENEM_2023_AMOSTRA.csv.gz`, uma amostra aleatoria de 100 mil participantes (aprox. 1,1 MB). Na versao publicada, medias e percentis sao estimativas da amostra; localmente, a base completa tem prioridade. Os microdados originais nao devem ser enviados ao GitHub.

Para reproduzir a amostra, coloque `MICRODADOS_ENEM_2023.csv` em `CSV/` e execute `py scripts\build_deploy_sample.py`.

## Publicar no Streamlit Community Cloud

1. Acesse https://share.streamlit.io/ e conecte sua conta GitHub.
2. Crie o app com este repositorio, branch `main` e arquivo principal `app.py`.
3. Clique em **Deploy**. O Streamlit gera o link publico quando a compilacao terminar.

## Fonte

Microdados publicos do ENEM publicados pelo INEP.
