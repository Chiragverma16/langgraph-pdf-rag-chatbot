from backend.tools import calculator, rag_tool


def test_calculator_add():
    out = calculator.invoke({"first_num": 2, "second_num": 3, "operation": "add"})
    assert out["result"] == 5


def test_calculator_division_by_zero():
    out = calculator.invoke({"first_num": 1, "second_num": 0, "operation": "div"})
    assert "error" in out


def test_calculator_unsupported_operation():
    out = calculator.invoke({"first_num": 1, "second_num": 2, "operation": "pow"})
    assert "error" in out


def test_rag_tool_without_document():
    out = rag_tool.invoke(
        {"query": "anything"}, config={"configurable": {"thread_id": "no-such-thread"}}
    )
    assert "error" in out
