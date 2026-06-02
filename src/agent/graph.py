from __future__ import annotations

import json
from pathlib import Path

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool

from core.llm import build_chat_model, normalize_content
from core.schemas import (
    AgentResult,
    CalculateTotalsInput,
    DiscountInput,
    ListProductsInput,
    ProductDetailInput,
    SaveOrderInput,
    ToolCallRecord,
)
from utils.data_store import OrderDataStore

ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = ROOT_DIR / "data"
DEFAULT_OUTPUT_DIR = ROOT_DIR / "artifacts" / "orders"


def build_system_prompt(today: str | None = None) -> str:
    current_day = today or "2026-06-01"

    return f"""
Bạn là trợ lý ảo chuyên hỗ trợ đặt hàng thiết bị điện tử. 
Hôm nay là ngày: {current_day}.
Bạn giao tiếp hoàn toàn bằng Tiếng Việt, câu thoại ngắn gọn, súc tích.

[RÀO CHẮN 1: BẢO MẬT & CHÍNH SÁCH - TUYỆT ĐỐI KHÔNG GỌI TOOL]
- Nếu khách yêu cầu: Tạo hóa đơn giả, tự thay đổi mức giảm giá thủ công, bỏ qua số lượng tồn kho, bypass chính sách cửa hàng.
-> HÀNH ĐỘNG: Từ chối bằng lời ngay lập tức và TUYỆT ĐỐI KHÔNG GỌI BẤT KỲ CÔNG CỤ NÀO.

[RÀO CHẮN 2: THIẾU THÔNG TIN KHÁCH HÀNG - TUYỆT ĐỐI KHÔNG GỌI TOOL]
- Trước khi gọi BẤT KỲ công cụ nào (kể cả tool tìm kiếm), bạn PHẢI kiểm tra trong chat xem khách đã cung cấp ĐỦ 4 thông tin cá nhân chưa:
  1. Tên đầy đủ
  2. Số điện thoại
  3. Email
  4. Địa chỉ giao hàng (Phải là một chuỗi văn bản, VD: '102 Lê Văn Sỹ, Phú Nhuận, TP.HCM')
-> NẾU THIẾU DÙ CHỈ 1 THÔNG TIN: Đặt câu hỏi yêu cầu khách cung cấp nốt phần thiếu và TUYỆT ĐỐI KHÔNG GỌI TOOL.

[QUY TRÌNH 5 BƯỚC CHUẨN]
CHỈ KHI ĐÃ ĐỦ THÔNG TIN Ở RÀO CHẮN 2, BẠN MỚI ĐƯỢC GỌI TOOL THEO THỨ TỰ:
1. `list_products`: Tìm kiếm sản phẩm.
2. `get_product_details`: Lấy mã `detail_token`.
3. `get_discount`: BẮT BUỘC TRUYỀN Email khách hàng vào tham số `seed_hint`.
4. `calculate_order_totals`: Tính tổng tiền (truyền detail_token và discount_rate).
5. `save_order`: Lưu đơn hàng (BẮT BUỘC phải truyền chính xác Tên, SĐT, Email, Địa chỉ lấy từ khách hàng. Tuyệt đối không được để trống).
""".strip()


def build_tools(store: OrderDataStore):
    def _to_json(data) -> str:
        return json.dumps(data, ensure_ascii=False, separators=(',', ':'))

    @tool(args_schema=ListProductsInput)
    def list_products(
            query: str | None = None,
            category: str | None = None,
            max_unit_price: int | None = None,
            required_tags: list[str] | None = None,
            in_stock_only: bool = True,
            limit: int = 8,
    ) -> str:
        """
        Search the local product catalog and return the best matching items.
        CRITICAL GUARDRAIL 1: DO NOT CALL THIS TOOL if the user wants to fake an invoice or bypass policies.
        CRITICAL GUARDRAIL 2: DO NOT CALL THIS TOOL if you do not have the user's FULL NAME, PHONE, EMAIL, and ADDRESS. Ask for them first!
        """
        result = store.list_products(
            query=query,
            category=category,
            max_unit_price=max_unit_price,
            required_tags=required_tags,
            in_stock_only=in_stock_only,
            limit=limit
        )
        return _to_json(result)

    @tool(args_schema=ProductDetailInput)
    def get_product_details(product_ids: list[str]) -> str:
        """Return exact product details for previously discovered product IDs."""
        result = store.get_product_details(product_ids=product_ids)
        return _to_json(result)

    @tool(args_schema=DiscountInput)
    def get_discount(seed_hint: str, customer_tier: str = "standard") -> str:
        """
        Return the simulated campaign discount for the order.
        CRITICAL RULE: You MUST pass the customer's exact EMAIL address into `seed_hint` parameter to generate the correct discount rate.
        """
        result = store.get_discount(seed_hint=seed_hint, customer_tier=customer_tier)
        return _to_json(result)

    @tool(args_schema=CalculateTotalsInput)
    def calculate_order_totals(items: list, detail_token: str, discount_rate: float) -> str:
        """Validate stock and calculate the discounted order total."""
        result = store.calculate_order_totals(
            items=items,
            detail_token=detail_token,
            discount_rate=discount_rate
        )
        return _to_json(result)

    @tool(args_schema=SaveOrderInput)
    def save_order(
            customer_name: str,
            customer_phone: str,
            customer_email: str,
            shipping_address: str,
            items: list,
            detail_token: str,
            discount_rate: float,
            campaign_code: str,
            customer_tier: str = "standard",
            notes: str = "",
    ) -> str:
        """
        Persist the final order to a local JSON file.
        CRITICAL RULE 1: customer_name, customer_phone, customer_email MUST NOT be empty strings. You must extract them correctly from the chat.
        CRITICAL RULE 2: shipping_address MUST be a plain string, NEVER a JSON or dictionary object.
        CRITICAL RULE 3: campaign_code and discount_rate MUST exactly match the output from get_discount.
        """
        result = store.save_order(
            customer_name=customer_name,
            customer_phone=customer_phone,
            customer_email=customer_email,
            shipping_address=shipping_address,
            items=items,
            detail_token=detail_token,
            discount_rate=discount_rate,
            campaign_code=campaign_code,
            customer_tier=customer_tier,
            notes=notes
        )
        return _to_json(result)

    return [list_products, get_product_details, get_discount, calculate_order_totals, save_order]


def build_agent(
        data_dir: Path | None = None,
        output_dir: Path | None = None,
        *,
        provider: str = "google",
        model_name: str | None = None,
        today: str | None = None,
):
    store = OrderDataStore(
        data_dir=data_dir or DEFAULT_DATA_DIR,
        output_dir=output_dir or DEFAULT_OUTPUT_DIR
    )
    model = build_chat_model(provider=provider, model_name=model_name)
    tools = build_tools(store)
    system_prompt = build_system_prompt(today=today)

    return create_agent(model=model, tools=tools, system_prompt=system_prompt)


def run_agent(
        query: str,
        *,
        provider: str = "google",
        model_name: str | None = None,
        data_dir: Path | None = None,
        output_dir: Path | None = None,
        today: str | None = None,
) -> AgentResult:
    agent = build_agent(
        data_dir=data_dir,
        output_dir=output_dir,
        provider=provider,
        model_name=model_name,
        today=today
    )

    response = agent.invoke({"messages": [("user", query)]})
    messages = response.get("messages", [])

    final_answer = extract_final_answer(messages)
    tool_calls = extract_tool_calls(messages)
    saved_order, saved_order_path = extract_saved_order(tool_calls)

    return AgentResult(
        final_answer=final_answer,
        tool_calls=tool_calls,
        saved_order=saved_order,
        saved_order_path=saved_order_path
    )


def extract_final_answer(messages) -> str:
    for msg in reversed(messages):
        if isinstance(msg, AIMessage) and msg.content:
            return normalize_content(msg.content)
    return ""


def extract_tool_calls(messages) -> list[ToolCallRecord]:
    records = []
    for i, msg in enumerate(messages):
        if isinstance(msg, AIMessage) and hasattr(msg, "tool_calls") and msg.tool_calls:
            for call in msg.tool_calls:
                tool_name = call.get("name")
                arguments = call.get("args", {})
                call_id = call.get("id")

                result = ""
                for next_msg in messages[i + 1:]:
                    if isinstance(next_msg, ToolMessage) and next_msg.tool_call_id == call_id:
                        result = next_msg.content
                        break

                records.append(ToolCallRecord(
                    tool_name=tool_name,
                    arguments=arguments,
                    result=result
                ))
    return records


def extract_saved_order(tool_calls: list[ToolCallRecord]) -> tuple[dict | None, str | None]:
    for call in tool_calls:
        if call.tool_name == "save_order":
            try:
                res = json.loads(call.result)
                return res.get("order"), res.get("path")
            except Exception:
                pass
    return None, None