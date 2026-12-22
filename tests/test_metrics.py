"""Testes automatizados para limpeza de dados, métricas e execução de ferramentas."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd

from src.agent import AgentConfig, ask_data_pilot
from src.metrics import (
    get_average_revenue_per_customer,
    get_average_ticket,
    get_cancellation_rate,
    get_monthly_revenue,
    get_revenue_by_category,
    get_top_cities,
    get_total_orders,
    get_total_revenue,
    get_unique_customers,
)
from src.prepare_data import load_clean_data, prepare_data
from src.tools import build_tool_schemas, execute_tool


class DataPilotCoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.raw_df = pd.DataFrame(
            [
                {
                    "order_id": "PED-1",
                    "order_date": "2025-01-10",
                    "customer_id": "C1",
                    "city": "São Paulo",
                    "category": "Eletrônicos",
                    "product": "Mouse",
                    "quantity": 2,
                    "unit_price": 100.0,
                    "status": "CONCLUIDO",
                },
                # Duplicado proposital
                {
                    "order_id": "PED-1",
                    "order_date": "2025-01-10",
                    "customer_id": "C1",
                    "city": "São Paulo",
                    "category": "Eletrônicos",
                    "product": "Mouse",
                    "quantity": 2,
                    "unit_price": 100.0,
                    "status": "CONCLUIDO",
                },
                {
                    "order_id": "PED-2",
                    "order_date": "15/02/2025",
                    "customer_id": "C1",
                    "city": "Rio de Janeiro",
                    "category": "Livros",
                    "product": "Python",
                    "quantity": 1,
                    "unit_price": 150.5,
                    "status": " completed ",
                },
                {
                    "order_id": "PED-3",
                    "order_date": "2025-02-20",
                    "customer_id": "C2",
                    "city": "Curitiba",
                    "category": "Eletrônicos",
                    "product": "Teclado",
                    "quantity": 1,
                    "unit_price": 300.0,
                    "status": "concluído",
                },
                {
                    "order_id": "PED-4",
                    "order_date": "2025-03-01",
                    "customer_id": "C3",
                    "city": "Curitiba",
                    "category": "Eletrônicos",
                    "product": "Monitor",
                    "quantity": 1,
                    "unit_price": 900.0,
                    "status": "CANCELADO",
                },
                {
                    "order_id": "PED-5",
                    "order_date": "2025-03-05",
                    "customer_id": "C4",
                    "city": "São Paulo",
                    "category": "Moda",
                    "product": "Camiseta",
                    "quantity": 1,
                    "unit_price": 80.0,
                    "status": "pending",
                },
            ]
        )

        self.temp_dir = tempfile.TemporaryDirectory()
        self.raw_path = Path(self.temp_dir.name) / "sales.csv"
        self.clean_path = Path(self.temp_dir.name) / "sales_clean.csv"
        self.raw_df.to_csv(self.raw_path, index=False, encoding="utf-8")
        _, self.stats = prepare_data(self.raw_path, self.clean_path)
        self.df = load_clean_data(self.clean_path)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_prepare_and_load_csv_format(self) -> None:
        self.assertEqual(self.stats["raw_rows"], 6)
        self.assertEqual(self.stats["clean_rows"], 5)
        self.assertEqual(self.stats["removed_rows"], 1)

        raw_text = self.clean_path.read_text(encoding="utf-8")
        self.assertIn(";", raw_text.splitlines()[0])
        self.assertIn("150,5", raw_text)
        self.assertTrue(pd.api.types.is_datetime64_any_dtype(self.df["order_date"]))
        self.assertEqual(set(self.df["status"].unique()), {"concluído", "cancelado", "pendente"})

    def test_core_metrics_only_completed_except_cancellation(self) -> None:
        # Concluídos: PED-1 (200.0), PED-2 (150.5), PED-3 (300.0) => total 650.5
        self.assertEqual(get_total_revenue(self.df)["value"], 650.5)
        self.assertEqual(get_total_orders(self.df)["value"], 3)
        self.assertEqual(get_average_ticket(self.df)["value"], 216.83)
        self.assertEqual(get_unique_customers(self.df)["value"], 2)
        # Cancelados: 1 de 5 pedidos => 20%
        self.assertEqual(get_cancellation_rate(self.df)["value"], 20.0)
        # Receita média por cliente: 650.5 / 2 = 325.25
        self.assertEqual(get_average_revenue_per_customer(self.df)["value"], 325.25)

    def test_filters_by_category_and_date(self) -> None:
        res_cat = get_total_revenue(self.df, category="Eletrônicos")
        self.assertEqual(res_cat["value"], 500.0)

        res_period = get_total_revenue(self.df, start_date="2025-02-01", end_date="2025-02-28")
        self.assertEqual(res_period["value"], 450.5)

        res_both = get_total_orders(
            self.df,
            category="Eletrônicos",
            start_date="2025-02-01",
            end_date="2025-02-28",
        )
        self.assertEqual(res_both["value"], 1)

    def test_monthly_cities_and_categories(self) -> None:
        monthly = get_monthly_revenue(self.df)
        self.assertEqual(len(monthly["months"]), 2)
        self.assertEqual(monthly["months"][0]["month"], "2025-01")
        self.assertEqual(monthly["months"][1]["revenue"], 450.5)

        top_cities = get_top_cities(self.df, top_n=2)
        self.assertEqual(top_cities["cities"][0]["city"], "Curitiba")
        self.assertEqual(top_cities["cities"][0]["revenue"], 300.0)

        by_cat = get_revenue_by_category(self.df)
        self.assertEqual(by_cat["categories"][0]["category"], "Eletrônicos")

    def test_tools_schema_and_execution(self) -> None:
        schemas = build_tool_schemas(["Eletrônicos", "Livros", "Moda"])
        names = {item["function"]["name"] for item in schemas}
        self.assertIn("get_average_revenue_per_customer", names)
        self.assertIn("get_top_cities", names)

        result = execute_tool("get_total_revenue", {"category": "Livros"}, self.df)
        self.assertEqual(result["value"], 150.5)
        self.assertEqual(result["formatted"], "R$ 150,50")

        unknown = execute_tool("ferramenta_inexistente", {}, self.df)
        self.assertIn("error", unknown)

    def test_agent_tool_calling_loop_mocked(self) -> None:
        first_reply = {
            "model": "openrouter/free",
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {
                                    "name": "get_average_revenue_per_customer",
                                    "arguments": json.dumps({}),
                                },
                            }
                        ],
                    }
                }
            ],
        }
        second_reply = {
            "model": "openrouter/free",
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "A receita média por cliente é de R$ 325,25 (2 clientes únicos).",
                    }
                }
            ],
        }

        mock_resp_1 = MagicMock()
        mock_resp_1.json.return_value = first_reply
        mock_resp_1.raise_for_status.return_value = None

        mock_resp_2 = MagicMock()
        mock_resp_2.json.return_value = second_reply
        mock_resp_2.raise_for_status.return_value = None

        cfg = AgentConfig(api_key="sk-or-test-key", model="openrouter/free")
        with patch("src.agent.requests.post", side_effect=[mock_resp_1, mock_resp_2]):
            reply = ask_data_pilot("Qual a receita média por cliente?", self.df, config=cfg)

        self.assertIsNone(reply.error)
        self.assertEqual(len(reply.tool_calls), 1)
        self.assertEqual(reply.tool_calls[0].name, "get_average_revenue_per_customer")
        self.assertEqual(reply.tool_calls[0].result["formatted"], "R$ 325,25")
        self.assertIn("R$ 325,25", reply.answer)


if __name__ == "__main__":
    unittest.main()
