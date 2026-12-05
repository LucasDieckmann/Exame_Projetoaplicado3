from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent
CSV_DIR = BASE_DIR / "CSV"
SCORE_COLUMNS = {
    "nota_linguagens": "NU_NOTA_LC",
    "nota_ciencias_humanas": "NU_NOTA_CH",
    "nota_ciencias_naturais": "NU_NOTA_CN",
    "nota_matematica": "NU_NOTA_MT",
    "nota_redacao": "NU_NOTA_REDACAO",
}

RENDA = {
    "A": "Nenhuma renda",
    "B": "Até R$ 1.320",
    "C": "R$ 1.320 - R$ 1.980",
    "D": "R$ 1.980 - R$ 2.640",
    "E": "R$ 2.640 - R$ 3.960",
    "F": "R$ 3.960 - R$ 5.280",
    "G": "R$ 5.280 - R$ 6.600",
    "H": "R$ 6.600 - R$ 7.920",
    "I": "R$ 7.920 - R$ 9.240",
    "J": "R$ 9.240 - R$ 10.560",
    "K": "R$ 10.560 - R$ 11.880",
    "L": "R$ 11.880 - R$ 13.200",
    "M": "R$ 13.200 - R$ 15.840",
    "N": "R$ 15.840 - R$ 19.800",
    "O": "R$ 19.800 - R$ 26.400",
    "P": "R$ 26.400 - R$ 39.600",
    "Q": "Acima de R$ 39.600",
}

RACA = {
    "0": "Não declarado",
    "1": "Branca",
    "2": "Preta",
    "3": "Parda",
    "4": "Amarela",
    "5": "Indígena",
    "6": "Não dispõe da informação",
}

ESCOLA = {
    "1": "Não respondeu",
    "2": "Escola pública",
    "3": "Escola privada",
    "4": "Exterior",
}


def listar_csvs() -> list[Path]:
    if not CSV_DIR.exists():
        return []
    return sorted(
        (
            p for p in CSV_DIR.iterdir()
            if p.is_file() and (p.suffix.lower() == ".csv" or p.name.lower().endswith(".csv.gz"))
        ),
        key=lambda p: p.name.lower(),
    )


@st.cache_data(show_spinner="Lendo e padronizando os microdados...")
def ler_csv(path_str: str, limit: int = 100_000) -> pd.DataFrame:
    path = Path(path_str)
    for separator in (";", ",", "\t"):
        for encoding in ("utf-8-sig", "latin1", "cp1252"):
            try:
                df = pd.read_csv(
                    path,
                    sep=separator,
                    encoding=encoding,
                    nrows=limit,
                    low_memory=False,
                )
                if len(df.columns) > 1:
                    return df
            except (UnicodeDecodeError, pd.errors.ParserError, pd.errors.EmptyDataError):
                continue
    return pd.DataFrame()


def mapear_valor(series: pd.Series, mapa: dict[str, str], padrao: str) -> pd.Series:
    return series.astype("string").str.strip().str.upper().map(mapa).fillna(padrao)


def carregar_dados(limit: int = 100_000) -> tuple[pd.DataFrame, dict[str, pd.DataFrame], bool]:
    participantes: list[pd.DataFrame] = []
    auxiliares: dict[str, pd.DataFrame] = {}

    arquivos = listar_csvs()
    fontes_completas = [
        path for path in arquivos
        if path.name.upper().startswith(("PARTICIPANTES_", "MICRODADOS_ENEM_"))
        and path.suffix.lower() == ".csv"
        and any(coluna in ler_csv(str(path), limit=0).columns for coluna in SCORE_COLUMNS.values())
    ]
    usa_amostra_publicada = not fontes_completas
    fontes = fontes_completas or [
        path for path in arquivos if path.name.upper().startswith("RADAR_ENEM_")
    ]

    for path in fontes:
        name = path.name.upper()
        cabecalho = ler_csv(str(path), limit=0)
        if not any(coluna in cabecalho.columns for coluna in SCORE_COLUMNS.values()):
            continue
        df = ler_csv(str(path), limit)
        if df.empty:
            continue

        data = df.copy()
        data["ano"] = pd.to_numeric(
            data["NU_ANO"] if "NU_ANO" in data.columns else pd.Series(name[-8:-4], index=data.index),
            errors="coerce",
        )
        data["sexo"] = data["TP_SEXO"].map({"M": "Masculino", "F": "Feminino"}).fillna("Não informado") if "TP_SEXO" in data else "Não informado"
        data["uf"] = data["SG_UF_PROVA"].astype("string").str.strip().fillna("Não informado") if "SG_UF_PROVA" in data else "Não informado"
        data["raca"] = mapear_valor(data["TP_COR_RACA"], RACA, "Não informado") if "TP_COR_RACA" in data else "Não informado"
        data["renda"] = mapear_valor(data["Q006"], RENDA, "Não informado") if "Q006" in data else "Não informado"
        data["escola"] = mapear_valor(data["TP_ESCOLA"], ESCOLA, "Não informado") if "TP_ESCOLA" in data else "Não informado"

        for campo, coluna in SCORE_COLUMNS.items():
            data[campo] = pd.to_numeric(data[coluna], errors="coerce") if coluna in data else np.nan
        score_cols = list(SCORE_COLUMNS)
        data["nota_media_geral"] = data[score_cols].mean(axis=1, skipna=True)
        participantes.append(data)

    base = pd.concat(participantes, ignore_index=True) if participantes else pd.DataFrame()
    return base, auxiliares, usa_amostra_publicada


def filtro_seguro(df: pd.DataFrame, coluna: str, valores: Iterable[str]) -> pd.DataFrame:
    valores = list(valores)
    if not valores:
        return df
    return df[df[coluna].isin(valores)].copy()


def calcular_resultado(nota: float, distribuicao: pd.Series) -> dict[str, float | int]:
    valores = pd.to_numeric(distribuicao, errors="coerce").dropna()
    if valores.empty:
        return {"percentil": 0.0, "z": 0.0, "media": 0.0, "desvio": 0.0, "acima": 0}
    percentil = float((valores <= nota).mean() * 100)
    media = float(valores.mean())
    desvio = float(valores.std(ddof=0))
    z = (nota - media) / desvio if desvio > 0 else 0.0
    return {
        "percentil": percentil,
        "z": z,
        "media": media,
        "desvio": desvio,
        "acima": int((valores > nota).sum()),
    }


def render_sidebar(base: pd.DataFrame) -> tuple[list[int], list[str], list[str], list[str], list[str]]:
    st.sidebar.header("Filtros populacionais")
    anos = sorted(base["ano"].dropna().astype(int).unique().tolist()) if "ano" in base else []
    ufs = sorted(base["uf"].dropna().unique().tolist()) if "uf" in base else []
    rendas = sorted(base["renda"].dropna().unique().tolist(), key=lambda x: list(RENDA.values()).index(x) if x in RENDA.values() else 999) if "renda" in base else []
    racas = sorted(base["raca"].dropna().unique().tolist()) if "raca" in base else []
    escolas = sorted(base["escola"].dropna().unique().tolist()) if "escola" in base else []

    ano_padrao = [2023] if 2023 in anos else (anos[-1:] if anos else [])
    ano = st.sidebar.multiselect("Ano", anos, default=ano_padrao)
    uf = st.sidebar.multiselect("UF", ufs)
    renda = st.sidebar.multiselect("Faixa de renda familiar", [x for x in rendas if x != "Não informado"])
    raca = st.sidebar.multiselect("Raça/cor", [x for x in racas if x not in ("Não informado", "Não declarado")])
    escola = st.sidebar.multiselect("Tipo de escola", [x for x in escolas if x not in ("Não informado", "Não respondeu")])
    return ano, uf, renda, raca, escola


def aplicar_filtros(base: pd.DataFrame, selecao: tuple[list[int], list[str], list[str], list[str], list[str]]) -> pd.DataFrame:
    ano, uf, renda, raca, escola = selecao
    filtro = base.copy()
    if ano:
        filtro = filtro[filtro["ano"].isin(ano)]
    for coluna, valores in (("uf", uf), ("renda", renda), ("raca", raca), ("escola", escola)):
        filtro = filtro_seguro(filtro, coluna, valores)
    return filtro


def painel_diagnostico(populacao: pd.DataFrame) -> None:
    st.subheader("Diagnóstico individual")
    st.caption("Informe suas notas. Os resultados são calculados apenas na população selecionada pelos filtros.")

    col1, col2, col3 = st.columns(3)
    with col1:
        ling = st.number_input("Linguagens", 0.0, 1000.0, 650.0, 10.0)
        cn = st.number_input("Ciências da Natureza", 0.0, 1000.0, 650.0, 10.0)
    with col2:
        ch = st.number_input("Ciências Humanas", 0.0, 1000.0, 650.0, 10.0)
        mt = st.number_input("Matemática", 0.0, 1000.0, 650.0, 10.0)
    with col3:
        redacao = st.number_input("Redação", 0.0, 1000.0, 650.0, 10.0)

    entrada = {
        "Linguagens": ling,
        "Ciências Humanas": ch,
        "Ciências da Natureza": cn,
        "Matemática": mt,
        "Redação": redacao,
    }
    metrica = st.selectbox("Métrica principal", list(entrada))
    nota = entrada[metrica]
    coluna = {
        "Linguagens": "nota_linguagens",
        "Ciências Humanas": "nota_ciencias_humanas",
        "Ciências da Natureza": "nota_ciencias_naturais",
        "Matemática": "nota_matematica",
        "Redação": "nota_redacao",
    }[metrica]

    comparavel = populacao[coluna].dropna() if coluna in populacao else pd.Series(dtype=float)
    resultado = calcular_resultado(nota, comparavel)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Percentil", f"{resultado['percentil']:.1f}")
    c2.metric("Z-score", f"{resultado['z']:+.2f}")
    c3.metric("Média da população", f"{resultado['media']:.1f}")
    c4.metric("Posição aproximada", f"top {max(0.0, 100.0 - resultado['percentil']):.1f}%")

    if comparavel.empty:
        st.warning("Não há notas suficientes para esta comparação.")
        return

    dados = pd.DataFrame({"nota": comparavel})
    fig = px.histogram(dados, x="nota", nbins=40, title=f"Distribuição de {metrica}", labels={"nota": metrica})
    fig.add_vline(x=nota, line_dash="dash", line_color="#ef4444", annotation_text="Sua nota")
    st.plotly_chart(fig, width="stretch")


def painel_comparativos(populacao: pd.DataFrame) -> None:
    st.subheader("Módulos comparativos")

    tab1, tab2, tab3 = st.tabs(["Equidade socioeconômica", "Tipo de escola", "Perfil regional"])

    with tab1:
        dados = populacao.dropna(subset=["nota_media_geral", "renda"])
        dados = dados[dados["renda"] != "Não informado"]
        if dados.empty:
            st.info("Selecione uma faixa de renda ou carregue dados com a coluna Q006.")
        else:
            resumo = dados.groupby("renda", as_index=False).agg(
                nota_media=("nota_media_geral", "mean"),
                participantes=("nota_media_geral", "count"),
            )
            resumo["nota_media"] = resumo["nota_media"].round(2)
            fig = px.bar(resumo, x="renda", y="nota_media", text="nota_media", title="Nota média por renda familiar")
            fig.update_layout(xaxis_tickangle=-35)
            st.plotly_chart(fig, width="stretch")
            st.dataframe(resumo, width="stretch", hide_index=True)

    with tab2:
        dados = populacao.dropna(subset=["nota_media_geral", "escola"])
        dados = dados[~dados["escola"].isin(["Não informado", "Não respondeu"])]
        if dados.empty:
            st.info("Não há dados suficientes sobre tipo de escola.")
        else:
            resumo = dados.groupby("escola", as_index=False)["nota_media_geral"].mean().round(2)
            resumo.columns = ["escola", "nota_media"]
            fig = px.bar(resumo, x="escola", y="nota_media", color="escola", title="Desempenho por tipo de escola")
            st.plotly_chart(fig, width="stretch")

    with tab3:
        dados = populacao.dropna(subset=["nota_media_geral", "uf"])
        if dados.empty:
            st.info("Não há dados regionais disponíveis.")
        else:
            resumo = dados.groupby("uf", as_index=False)["nota_media_geral"].mean().sort_values("nota_media_geral", ascending=False).head(27)
            fig = px.bar(resumo, x="uf", y="nota_media_geral", title="Nota média por UF", labels={"nota_media_geral": "Nota média"})
            st.plotly_chart(fig, width="stretch")


def painel_dados(base: pd.DataFrame, auxiliares: dict[str, pd.DataFrame]) -> None:
    st.subheader("Engenharia e qualidade dos dados")

    arquivos = listar_csvs()
    metadados = []
    for path in arquivos:
        metadados.append({"arquivo": path.name, "tamanho_MB": round(path.stat().st_size / 1024 / 1024, 2)})
    st.dataframe(pd.DataFrame(metadados), width="stretch", hide_index=True)

    c1, c2, c3 = st.columns(3)
    c1.metric("Arquivos CSV", len(arquivos))
    c2.metric("Linhas padronizadas", f"{len(base):,}")
    c3.metric("Colunas padrão", len(base.columns))

    if "nota_media_geral" in base:
        validas = base["nota_media_geral"].notna()
        st.progress(float(validas.mean()) if len(base) else 0.0, text=f"{validas.mean():.1%} dos registros possuem nota")

    st.caption("Legendas oficiais: renda (Q006), raça/cor (TP_COR_RACA), escola (TP_ESCOLA) e sexo (TP_SEXO).")
    if auxiliares:
        st.write("Bases auxiliares detectadas:", ", ".join(auxiliares))


def main() -> None:
    st.set_page_config(page_title="Radar ENEM", page_icon="", layout="wide")
    st.markdown(
        """
        <style>
        :root {
            --ink: #f8fafc;
            --muted: #a5b4c7;
            --line: #243247;
            --blue: #60a5fa;
            --blue-soft: #172b49;
            --surface: #111827;
            --canvas: #0b1120;
        }

        .stApp {
            background: var(--canvas);
            color: var(--ink);
        }

        [data-testid="stHeader"] {
            background: rgba(11, 17, 32, 0.96);
            border-bottom: 1px solid var(--line);
        }

        [data-testid="stSidebar"] {
            background: #111827;
            border-right: 1px solid var(--line);
        }

        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
            color: var(--muted);
        }

        [data-testid="stMainBlockContainer"] {
            max-width: 1180px;
            padding-top: 2.2rem;
            padding-bottom: 4rem;
        }

        [data-testid="stMetric"] {
            background: var(--surface);
            border: 1px solid var(--line);
            border-radius: 16px;
            padding: 18px 20px;
            box-shadow: 0 10px 28px rgba(0, 0, 0, 0.18);
        }

        [data-testid="stMetricLabel"] {
            color: var(--muted);
            font-size: 0.82rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }

        [data-testid="stMetricValue"] {
            color: var(--ink);
            font-size: 1.75rem;
            font-weight: 800;
        }

        .stTabs [data-baseweb="tab-list"] {
            gap: 6px;
            background: var(--surface);
            border: 1px solid var(--line);
            border-radius: 14px;
            padding: 5px;
        }

        .stTabs [data-baseweb="tab"] {
            height: 42px;
            border: 0;
            border-radius: 10px;
            color: var(--muted);
            padding: 0 18px;
            font-weight: 700;
        }

        .stTabs [aria-selected="true"] {
            background: var(--blue-soft);
            color: var(--blue);
        }

        [data-testid="stNumberInput"], [data-testid="stSelectbox"] {
            background: var(--surface);
            border-radius: 12px;
        }

        [data-testid="stNumberInput"] input,
        [data-testid="stSelectbox"] [data-baseweb="select"] {
            color: var(--ink) !important;
            background: #111827 !important;
        }

        [data-testid="stTextInput"] input {
            color: var(--ink) !important;
            background: #111827 !important;
        }

        [data-testid="stDataFrame"] {
            border: 1px solid var(--line);
            border-radius: 12px;
            overflow: hidden;
        }

        [data-testid="stPlotlyChart"] {
            background: var(--surface);
            border: 1px solid var(--line);
            border-radius: 16px;
            padding: 10px;
        }

        .hero {
            display: flex;
            align-items: center;
            justify-content: space-between;
            background: linear-gradient(120deg, #172554 0%, #1d4ed8 58%, #2563eb 100%);
            color: white;
            border-radius: 20px;
            padding: 24px 28px;
            margin-bottom: 18px;
            box-shadow: 0 16px 36px rgba(37, 99, 235, 0.16);
        }

        .hero h1 {
            margin: 0 0 6px 0;
            color: white;
            font-size: 2rem;
            letter-spacing: -0.03em;
        }

        .hero p {
            margin: 0;
            color: #dbeafe;
            font-size: 0.95rem;
        }

        .hero-badge {
            border: 1px solid rgba(255,255,255,0.24);
            background: rgba(255,255,255,0.10);
            border-radius: 999px;
            padding: 8px 12px;
            font-size: 0.78rem;
            font-weight: 700;
        }

        #MainMenu, footer { visibility: hidden; }
        [data-testid="stDeployButton"] { display: none; }
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        <div class="hero">
            <div>
                <h1>Radar ENEM</h1>
                <p>Diagnóstico educacional com microdados públicos do INEP</p>
            </div>
            <div class="hero-badge">DADOS PÚBLICOS · INEP</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    limit = st.sidebar.select_slider(
        "Registros carregados por arquivo",
        options=[10_000, 25_000, 50_000, 100_000, 250_000],
        value=100_000,
    )
    base, auxiliares, usa_amostra_publicada = carregar_dados(limit)
    if base.empty:
        st.error("Nenhuma base com notas do ENEM foi encontrada em CSV/.")
        st.stop()
    if usa_amostra_publicada:
        st.info("Esta versão pública usa uma amostra aleatória de até 100 mil participantes do ENEM 2023; percentis e médias são estimativas da amostra.")

    selecao = render_sidebar(base)
    populacao = aplicar_filtros(base, selecao)

    if populacao.empty:
        st.warning("Nenhum registro corresponde aos filtros selecionados.")
        st.stop()

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Participantes", f"{len(populacao):,}")
    notas_validas = pd.to_numeric(populacao["nota_media_geral"], errors="coerce").dropna()
    m2.metric("Nota média", f"{notas_validas.mean():.2f}" if not notas_validas.empty else "N/A")
    m3.metric("Anos", ", ".join(map(str, sorted(populacao["ano"].dropna().astype(int).unique()))))
    m4.metric("UFs", populacao["uf"].nunique())

    tab1, tab2, tab3, tab4 = st.tabs(["Meu diagnóstico", "Comparações", "Redação", "Dados"])

    with tab1:
        painel_diagnostico(populacao)
    with tab2:
        painel_comparativos(populacao)
    with tab3:
        st.subheader("Redação")
        dados_redacao = populacao.dropna(subset=["nota_redacao"])
        if dados_redacao.empty:
            st.info("As notas de redação não estão disponíveis na amostra selecionada.")
        else:
            fig = px.histogram(dados_redacao, x="nota_redacao", nbins=30, title="Distribuição da nota de redação")
            st.plotly_chart(fig, width="stretch")
            st.metric("Média de redação", f"{dados_redacao['nota_redacao'].mean():.2f}")
    with tab4:
        painel_dados(base, auxiliares)


if __name__ == "__main__":
    main()
