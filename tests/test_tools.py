from rag_agent_app.tools import calculate, read_local_file, web_search


def test_calculator():
    assert calculate("(12 + 3) * 2") == "30"


def test_calculator_rejects_code():
    assert "Calculator error" in calculate("__import__('os').system('echo bad')")


def test_local_file_reader_rejects_parent_traversal(tmp_path):
    assert "restricted" in read_local_file("../outside.txt")


def test_calculator_rejects_huge_exponent_quickly():
    assert "too large" in calculate("9**9**9")


def test_calculator_rejects_imports():
    assert "arithmetic" in calculate("__import__('os').system('echo bad')")


def test_web_search_labels_ddgs_backend(monkeypatch):
    import rag_agent_app.tools as tools

    monkeypatch.setattr(
        tools,
        "_ddgs_text",
        lambda query, timeout, max_results: [
            {"title": "Python release", "body": "3.13 released", "href": "https://python.org"}
        ],
    )
    result = web_search("python release", sleep=lambda _: None)
    assert result.startswith("ddgs:")
    assert "Python release" in result
    assert "3.13 released" in result


def test_web_search_retries_transient_error_once(monkeypatch):
    import rag_agent_app.tools as tools

    calls: list[int] = []
    sleeps: list[float] = []

    def failing(query, timeout, max_results):
        calls.append(1)
        raise TimeoutError("timed out")

    monkeypatch.setattr(tools, "_ddgs_text", failing)
    result = web_search("q", sleep=sleeps.append)
    assert calls == [1, 1]
    assert sleeps == [1.0]
    assert result == "Web search error (ddgs): transient failure"


def test_web_search_nontransient_error_is_friendly(monkeypatch):
    import rag_agent_app.tools as tools

    calls: list[int] = []

    def failing(query, timeout, max_results):
        calls.append(1)
        raise ValueError("bad request")

    monkeypatch.setattr(tools, "_ddgs_text", failing)
    result = web_search("q", sleep=lambda _: None)
    assert calls == [1]
    assert result == "Web search error (ddgs): ValueError"


def test_tavily_is_not_imported_without_a_key(monkeypatch):
    import builtins

    import rag_agent_app.tools as tools

    real_import = builtins.__import__

    def guarded(name, *args, **kwargs):
        if name == "langchain_tavily" or name.startswith("langchain_tavily."):
            raise AssertionError("langchain_tavily must not be imported without a key")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded)
    monkeypatch.setattr(tools, "_ddgs_text", lambda query, timeout, max_results: [])
    result = web_search("q", sleep=lambda _: None)
    assert result == "ddgs: No results found"


def test_web_search_uses_langchain_tavily_with_a_key(monkeypatch):
    import sys
    from types import ModuleType

    import rag_agent_app.tools as tools

    constructed: dict = {}

    class FakeTavily:
        def __init__(self, **kwargs):
            constructed.update(kwargs)

        def invoke(self, query):
            return [{"title": "Tavily result", "content": "verified"}]

    module = ModuleType("langchain_tavily")
    module.TavilySearch = FakeTavily
    monkeypatch.setitem(sys.modules, "langchain_tavily", module)
    monkeypatch.setattr(tools, "_ddgs_text", lambda *args: (_ for _ in ()).throw(AssertionError))
    result = web_search("q", tavily_key="fake-key", sleep=lambda _: None)
    assert result.startswith("tavily:")
    assert "Tavily result" in result
    assert constructed["tavily_api_key"] == "fake-key"


def test_tavily_dict_payload_formats_content_not_keys(monkeypatch):
    import sys
    from types import ModuleType

    import rag_agent_app.tools as tools

    payload = {
        "query": "python 3.13 release date",
        "follow_up_questions": None,
        "answer": "Python 3.13 was released on October 7, 2024.",
        "images": [],
        "results": [
            {
                "title": "PEP 719 – Python 3.13 Release Schedule",
                "url": "https://peps.python.org/pep-0719/",
                "content": "Python 3.13 release schedule and milestones.",
                "score": 0.99,
                "raw_content": None,
            },
            {
                "title": "Python 3.13",
                "url": "https://www.python.org/downloads/release/python-3130/",
                "content": "This is the final release of Python 3.13.",
            },
        ],
        "response_time": 1.23,
        "request_id": "req-abc",
    }

    class FakeTavily:
        def __init__(self, **kwargs):
            pass

        def invoke(self, query):
            return payload

    module = ModuleType("langchain_tavily")
    module.TavilySearch = FakeTavily
    monkeypatch.setitem(sys.modules, "langchain_tavily", module)
    result = web_search("q", tavily_key="fake-key", sleep=lambda _: None)

    assert result.startswith("tavily: Answer: Python 3.13 was released on October 7, 2024.")
    assert "1. PEP 719" in result
    assert "https://peps.python.org/pep-0719/" in result
    assert "2. Python 3.13" in result
    for raw_key in ("follow_up_questions", "response_time", "request_id", "raw_content"):
        assert raw_key not in result


def test_ddgs_payload_formats_numbered_results(monkeypatch):
    import rag_agent_app.tools as tools

    monkeypatch.setattr(
        tools,
        "_ddgs_text",
        lambda query, timeout, max_results: [
            {
                "title": "PEP 719 – Python 3.13 Release Schedule",
                "body": "October 7, 2024 is the final release.",
                "href": "https://peps.python.org/pep-0719/",
            },
            "Plain search result",
        ],
    )
    result = web_search("q", sleep=lambda _: None)
    assert result.startswith("ddgs: 1. PEP 719")
    assert "(https://peps.python.org/pep-0719/): October 7, 2024" in result
    assert "2. Plain search result" in result


def test_empty_web_results_are_explicit(monkeypatch):
    import sys
    from types import ModuleType

    import rag_agent_app.tools as tools

    monkeypatch.setattr(tools, "_ddgs_text", lambda query, timeout, max_results: [])
    assert web_search("q", sleep=lambda _: None) == "ddgs: No results found"

    class FakeTavily:
        def __init__(self, **kwargs):
            pass

        def invoke(self, query):
            return {"query": query, "results": [], "answer": ""}

    module = ModuleType("langchain_tavily")
    module.TavilySearch = FakeTavily
    monkeypatch.setitem(sys.modules, "langchain_tavily", module)
    assert (
        web_search("q", tavily_key="fake-key", sleep=lambda _: None)
        == "tavily: No results found"
    )
