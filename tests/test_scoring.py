from qrc import ifeval
from qrc.suites import coding_score, final_answer, math_score, reasoning_score, tools_score


def test_final_answer_takes_last():
    assert final_answer("Answer: 3\nwait, recheck\nAnswer: **42**") == "42"


def test_math():
    it = {"answer": "1200"}
    assert math_score(it, {"content": "So 1,200 total.\nAnswer: $1,200"})
    assert not math_score(it, {"content": "Answer: 120"})


def test_reasoning_choice_and_text():
    assert reasoning_score({"task": "x", "target": "(C)"}, {"content": "Answer: (C) the blue one"})
    assert not reasoning_score({"task": "x", "target": "(C)"}, {"content": "Answer: (B)"})
    assert reasoning_score({"task": "web_of_lies", "target": "Yes"}, {"content": "Answer: yes."})
    assert not reasoning_score({"task": "web_of_lies", "target": "No"}, {"content": "Answer: Not sure"})


def test_coding_runs_tests():
    it = {"prompt": "def add(a, b):\n    \"\"\"add\"\"\"\n", "entry_point": "add",
          "test": "def check(f):\n    assert f(2, 3) == 5\n"}
    assert coding_score(it, {"content": "```python\ndef add(a, b):\n    return a + b\n```"})
    assert not coding_score(it, {"content": "```python\ndef add(a, b):\n    return a - b\n```"})


def test_tools_ast_match():
    it = {"answer": [{"math.hypot": {"x": [4], "y": [5], "z": ["", 0]}}]}
    call = lambda args: {"tool_calls": [{"name": "math_hypot", "arguments": args}]}
    assert tools_score(it, call({"x": 4, "y": 5}))
    assert tools_score(it, call({"x": 4.0, "y": 5, "z": 0}))
    assert not tools_score(it, call({"x": 4}))
    assert not tools_score(it, call({"x": 4, "y": 5, "w": 1}))
    assert not tools_score(it, {"tool_calls": []})


def test_ifeval_checks():
    assert ifeval.check("hello world", ["change_case:english_lowercase", "punctuation:no_comma"], [{}, {}]) == [True, True]
    assert ifeval.check("<<Title>>\nBody", ["detectable_format:title"], [{}]) == [True]
    assert ifeval.check("a\n\nb", ["length_constraints:nth_paragraph_first_word"],
                        [{"num_paragraphs": 2, "nth_paragraph": 2, "first_word": "b"}]) == [True]
    assert ifeval.check("one *** two", ["length_constraints:number_paragraphs"], [{"num_paragraphs": 2}]) == [True]
    assert ifeval.check('```json\n{"a": 1}\n```', ["detectable_format:json_format"], [{}]) == [True]
