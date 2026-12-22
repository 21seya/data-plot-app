"""Camada 1 — Preparação e limpeza dos dados de vendas.

Lê data/raw/sales.csv, converte datas, padroniza o status, remove duplicados,
cria a coluna de receita (revenue) e salva data/processed/sales_clean.csv com
separador ';' e decimal ',', lendo depois exatamente no mesmo formato.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = BASE_DIR / "data" / "raw" / "sales.csv"
CLEAN_DATA_PATH = BASE_DIR / "data" / "processed" / "sales_clean.csv"

STATUS_MAP = {
    "concluido": "concluído",
    "concluído": "concluído",
    "completed": "concluído",
    "complete": "concluído",
    "cancelado": "cancelado",
    "canceled": "cancelado",
    "cancelled": "cancelado",
    "pendente": "pendente",
    "pending": "pendente",
}


def parse_mixed_date(value: object) -> pd.Timestamp:
    """Converte datas nos formatos YYYY-MM-DD ou DD/MM/YYYY sem inverter dia/mês."""
    if pd.isna(value):
        return pd.NaT
    text = str(value).strip()
    if "/" in text:
        return pd.to_datetime(text, format="%d/%m/%Y", errors="coerce")
    return pd.to_datetime(text, format="%Y-%m-%d", errors="coerce")


def normalize_status(value: object) -> str:
    """Padroniza o status do pedido para: concluído, cancelado ou pendente."""
    if pd.isna(value):
        return "desconhecido"
    cleaned = str(value).strip().lower()
    return STATUS_MAP.get(cleaned, cleaned)


def clean_sales_dataframe(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Aplica todas as regras de limpeza no DataFrame bruto."""
    df = raw_df.copy()

    # Remove espaços extras em colunas textuais
    text_columns = ["order_id", "customer_id", "city", "category", "product", "status"]
    for col in text_columns:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()

    # Converte datas mistas com segurança
    df["order_date"] = df["order_date"].apply(parse_mixed_date)

    # Padroniza status
    df["status"] = df["status"].apply(normalize_status)

    # Converte valores numéricos
    df["quantity"] = pd.to_numeric(df["quantity"], errors="coerce")
    df["unit_price"] = pd.to_numeric(df["unit_price"], errors="coerce")

    # Remove registros inválidos sem data, quantidade ou preço
    df = df.dropna(subset=["order_id", "order_date", "quantity", "unit_price"])
    df = df[(df["quantity"] > 0) & (df["unit_price"] >= 0)]

    # Remove linhas duplicadas exatas e pedidos repetidos por order_id
    df = df.drop_duplicates()
    df = df.drop_duplicates(subset=["order_id"], keep="first")

    # Ajusta tipos e cria coluna de receita
    df["quantity"] = df["quantity"].astype(int)
    df["unit_price"] = df["unit_price"].round(2)
    df["revenue"] = (df["quantity"] * df["unit_price"]).round(2)

    # Coluna auxiliar ano-mês para análises temporais
    df["year_month"] = df["order_date"].dt.strftime("%Y-%m")

    # Ordena cronologicamente
    df = df.sort_values(["order_date", "order_id"]).reset_index(drop=True)
    return df


def prepare_data(
    raw_path: Path = RAW_DATA_PATH,
    clean_path: Path = CLEAN_DATA_PATH,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Executa o pipeline completo de preparação e salva o CSV limpo."""
    if not raw_path.exists():
        raise FileNotFoundError(
            f"Arquivo bruto não encontrado: {raw_path}. "
            "Execute 'python scripts/generate_raw_data.py' primeiro."
        )

    raw_df = pd.read_csv(raw_path, encoding="utf-8")
    clean_df = clean_sales_dataframe(raw_df)

    clean_path.parent.mkdir(parents=True, exist_ok=True)
    clean_df.to_csv(
        clean_path,
        index=False,
        sep=";",
        decimal=",",
        encoding="utf-8",
        date_format="%Y-%m-%d",
    )

    stats = {
        "raw_rows": int(len(raw_df)),
        "clean_rows": int(len(clean_df)),
        "removed_rows": int(len(raw_df) - len(clean_df)),
    }
    return clean_df, stats


def load_clean_data(clean_path: Path = CLEAN_DATA_PATH) -> pd.DataFrame:
    """Lê o arquivo limpo usando exatamente ';' como separador e ',' como decimal."""
    if not clean_path.exists():
        clean_df, _ = prepare_data(clean_path=clean_path)
        return clean_df

    df = pd.read_csv(
        clean_path,
        sep=";",
        decimal=",",
        encoding="utf-8",
        parse_dates=["order_date"],
    )
    return df


if __name__ == "__main__":
    cleaned_df, summary = prepare_data()
    print("Limpeza concluída com sucesso!")
    print(f"- Linhas brutas:    {summary['raw_rows']}")
    print(f"- Linhas limpas:    {summary['clean_rows']}")
    print(f"- Linhas removidas: {summary['removed_rows']}")
    print(f"- Arquivo salvo em: {CLEAN_DATA_PATH}")
    print(f"- Receita (concluídos): R$ {cleaned_df.loc[cleaned_df['status'] == 'concluído', 'revenue'].sum():,.2f}")
