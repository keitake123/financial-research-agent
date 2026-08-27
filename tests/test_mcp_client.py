"""Unit tests for mcp_client's pure parsing helpers (no network)."""
import mcp_client


class FakeTool:
    def __init__(self, name, description, input_schema):
        self.name = name
        self.description = description
        self.input_schema = input_schema


class FakeText:
    type = "text"

    def __init__(self, text):
        self.text = text


def test_tools_to_schemas_shape():
    tools = [FakeTool(
        "company_profile", "profile",
        {"type": "object", "properties": {"ticker": {"type": "string"}}, "required": ["ticker"]},
    )]
    fn = mcp_client._tools_to_schemas(tools)[0]["function"]
    assert fn["name"] == "company_profile"
    assert fn["description"] == "profile"
    assert fn["parameters"]["required"] == ["ticker"]


def test_parse_result_single_block_is_the_value():
    content = [FakeText('{"name": "Apple", "pe": 37}')]
    assert mcp_client._parse_result(content) == {"name": "Apple", "pe": 37}


def test_parse_result_multiple_blocks_reassemble_a_list():
    content = [FakeText('{"headline": "a"}'), FakeText('{"headline": "b"}')]
    assert mcp_client._parse_result(content) == [{"headline": "a"}, {"headline": "b"}]


def test_parse_result_empty_is_none():
    assert mcp_client._parse_result([]) is None
