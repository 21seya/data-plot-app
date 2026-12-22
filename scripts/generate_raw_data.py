"""Gera uma base sintética e reprodutível de vendas brutas (data/raw/sales.csv).

Os dados simulam o export de uma loja de varejo brasileira com inconsistências
propositais (duplicados, espaços extras, status fora de padrão e datas em
formatos mistos) para demonstrar a etapa de limpeza em src/prepare_data.py.
"""

from __future__ import annotations

import csv
import random
from datetime import date, timedelta
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = BASE_DIR / "data" / "raw" / "sales.csv"

CATEGORIES = {
    "Eletrônicos": [
        ("Fone Bluetooth", 189.90),
        ("Teclado Mecânico", 349.50),
        ("Mouse Sem Fio", 129.00),
        ("Monitor 24\"", 899.90),
        ("Webcam Full HD", 249.90),
    ],
    "Casa e Cozinha": [
        ("Cafeteira Elétrica", 219.90),
        ("Air Fryer 4L", 459.00),
        ("Liquidificador", 179.90),
        ("Jogo de Panelas", 389.00),
        ("Luminária de Mesa", 95.50),
    ],
    "Moda": [
        ("Tênis Casual", 279.90),
        ("Jaqueta Corta-Vento", 229.00),
        ("Mochila Urbana", 199.90),
        ("Camiseta Algodão", 79.90),
        ("Boné Clássico", 59.90),
    ],
    "Livros": [
        ("Python para Análise de Dados", 119.90),
        ("Arquitetura Limpa", 94.90),
        ("Storytelling com Dados", 109.90),
        ("Entendendo Algoritmos", 89.90),
        ("SQL Prático", 74.90),
    ],
    "Esportes": [
        ("Garrafa Térmica 1L", 115.00),
        ("Tapete de Yoga", 89.90),
        ("Kit Elásticos", 69.90),
        ("Relógio Esportivo", 399.00),
        ("Corda de Pular", 49.90),
    ],
}

CITIES = [
    ("São Paulo", 0.24),
    ("Rio de Janeiro", 0.16),
    ("Belo Horizonte", 0.12),
    ("Curitiba", 0.10),
    ("Porto Alegre", 0.09),
    ("Salvador", 0.08),
    ("Brasília", 0.08),
    ("Recife", 0.07),
    ("Fortaleza", 0.06),
]

STATUS_VARIANTS = {
    "concluído": ["concluído", "Concluído", "CONCLUIDO", "concluido ", " completed "],
    "cancelado": ["cancelado", "Cancelado", "CANCELADO", " cancelled ", "canceled"],
    "pendente": ["pendente", "Pendente", " PENDENTE ", "pending"],
}


def weighted_choice(rng: random.Random, items: list[tuple[str, float]]) -> str:
    names = [name for name, _ in items]
    weights = [weight for _, weight in items]
    return rng.choices(names, weights=weights, k=1)[0]


def format_date_messy(rng: random.Random, order_date: date) -> str:
    style = rng.random()
    if style < 0.70:
        return order_date.strftime("%Y-%m-%d")
    if style < 0.90:
        return order_date.strftime("%d/%m/%Y")
    return f" {order_date.strftime('%Y-%m-%d')} "


def generate_sales_csv(output_path: Path = RAW_DATA_PATH, num_orders: int = 320, seed: int = 42) -> None:
    rng = random.Random(seed)
    start_date = date(2025, 1, 1)
    customers = [f"CUST-{i:03d}" for i in range(1, 111)]

    # Sazonalidade leve (mais vendas em maio, novembro e dezembro)
    month_weights = {
        1: 0.75, 2: 0.70, 3: 0.85, 4: 0.90, 5: 1.15, 6: 0.95,
        7: 0.90, 8: 1.00, 9: 0.95, 10: 1.05, 11: 1.45, 12: 1.35,
    }
    valid_dates: list[date] = []
    date_weights: list[float] = []
    cursor = start_date
    end_date = date(2025, 12, 31)
    while cursor <= end_date:
        valid_dates.append(cursor)
        date_weights.append(month_weights[cursor.month])
        cursor += timedelta(days=1)

    rows: list[dict[str, object]] = []
    for idx in range(1, num_orders + 1):
        order_id = f"PED-{1000 + idx}"
        order_date = rng.choices(valid_dates, weights=date_weights, k=1)[0]
        customer_id = rng.choice(customers)
        city = weighted_choice(rng, CITIES)
        category = rng.choice(list(CATEGORIES.keys()))
        product, base_price = rng.choice(CATEGORIES[category])

        quantity = rng.choices([1, 2, 3, 4], weights=[0.56, 0.26, 0.12, 0.06], k=1)[0]
        variation = rng.uniform(0.95, 1.05)
        unit_price = round(base_price * variation, 2)

        raw_status_key = rng.choices(
            ["concluído", "cancelado", "pendente"],
            weights=[0.78, 0.14, 0.08],
            k=1,
        )[0]
        status = rng.choice(STATUS_VARIANTS[raw_status_key])

        # Adiciona ruído ocasional de espaços em branco
        if rng.random() < 0.08:
            category = f" {category} "
        if rng.random() < 0.08:
            city = f" {city} "

        rows.append(
            {
                "order_id": order_id,
                "order_date": format_date_messy(rng, order_date),
                "customer_id": customer_id,
                "city": city,
                "category": category,
                "product": product,
                "quantity": quantity,
                "unit_price": f"{unit_price:.2f}",
                "status": status,
            }
        )

    # Inserção proposital de 12 linhas duplicadas para testar a deduplicação
    duplicates = [dict(row) for row in rng.sample(rows, k=12)]
    all_rows = rows + duplicates
    rng.shuffle(all_rows)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "order_id",
        "order_date",
        "customer_id",
        "city",
        "category",
        "product",
        "quantity",
        "unit_price",
        "status",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)

    print(
        f"Arquivo gerado: {output_path} "
        f"({len(rows)} pedidos únicos + {len(duplicates)} duplicados = {len(all_rows)} linhas)"
    )


if __name__ == "__main__":
    generate_sales_csv()
